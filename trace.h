#pragma once
#if defined(__APPLE__)
#include <libproc.h>
#include <mach/mach_time.h>
#include <sys/resource.h>
#include <unistd.h>
#elif defined(__linux__)
#include <sys/resource.h>
#endif

struct qrox_io {
    uint64_t faults, reads, cpu_us;
    bool valid;
};
static struct qrox_io qrox_io_snapshot(void) {
#if defined(__APPLE__)
    struct rusage_info_v2 r;
    mach_timebase_info_data_t tb;
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V2, (rusage_info_t *)&r)==0 &&
            mach_timebase_info(&tb)==KERN_SUCCESS && tb.denom) {
        const uint64_t ticks=r.ri_user_time+r.ri_system_time;
        const uint64_t us=(uint64_t)((double)ticks*tb.numer/tb.denom/1000.0);
        return (struct qrox_io){r.ri_pageins, r.ri_diskio_bytesread, us, true};
    }
#elif defined(__linux__)
    struct rusage r;
    if (getrusage(RUSAGE_SELF, &r)==0)
        return (struct qrox_io){(uint64_t)r.ru_majflt, (uint64_t)r.ru_inblock,
            (uint64_t)(r.ru_utime.tv_sec+r.ru_stime.tv_sec)*1000000 +
            r.ru_utime.tv_usec+r.ru_stime.tv_usec, true};
#endif
    return (struct qrox_io){0};
}

// One summary per graph, written after the last barrier by worker zero.
static const int qrox_q8_shapes[][2]={
    {3072,24},{3072,72},{3072,128},{3072,256},{3072,512},{3072,768},
    {3072,1536},{3072,3072},{3072,4096},{3072,4608},{3072,9216},{3072,12288},
    {768,3072},{1536,3072},{4096,3072},{12288,3072}
};
enum { QROX_SHAPES=sizeof(qrox_q8_shapes)/sizeof(*qrox_q8_shapes), QROX_WIDTHS=9, QROX_DENSE_START=GGML_OP_COUNT+3, QROX_MM_START=QROX_DENSE_START+QROX_WIDTHS*(6+QROX_SHAPES), QROX_EXPERT_START=QROX_MM_START+16, QROX_GROUPS=QROX_EXPERT_START+3*GGML_TYPE_COUNT };
struct qrox_stats {
    struct qrox_io io;
    bool split_q8;
    int advised, failed;
    int64_t nano_head_width;
    int placement[2][3];
    int64_t us[QROX_GROUPS];
    int calls[QROX_GROUPS];
    const struct ggml_tensor *weights[16];
};
static void qrox_trace_init(struct qrox_stats *stats) {
    memset(stats,0,sizeof(*stats));
    const char *split=getenv("QROX_TRACE_Q8_SHAPES");
    stats->split_q8=split && !strcmp(split,"1");
    const char *io=getenv("QROX_TRACE_IO");
    if(io && !strcmp(io,"1")) stats->io=qrox_io_snapshot();
}
static int qrox_expert_key(struct qrox_stats *stats, const struct ggml_tensor *node, int fused, bool types) {
    const struct ggml_tensor *weights=node->src[0];
    const bool down=weights->ne[0]==512 || (weights->type==GGML_TYPE_MXFP4 &&
        weights->ne[0]==4096 && weights->ne[1]==768);
    if (stats->io.valid) {
        const struct ggml_tensor *w=node->src[0];
        const char *name=w->buffer ? ggml_backend_buffer_name(w->buffer) : "";
        const int bank=!strcmp(name,"CPU_Mapped") ? 0 : !strcmp(name,"CPU_REPACK") ? 1 : 2;
        stats->placement[down][bank]++;
    }
    const int kind = fused ? 0 : down ? 2 : 1;
    return types ? QROX_EXPERT_START+3*node->src[0]->type+kind : GGML_OP_COUNT+kind;
}
static int qrox_mm_key(struct qrox_stats *stats, const struct ggml_tensor *w) {
    for (int i=0;i<16;++i) {
        const struct ggml_tensor *prev=stats->weights[i];
        if(!prev) stats->weights[i]=w;
        else if(prev->type!=w->type || prev->ne[0]!=w->ne[0] || prev->ne[1]!=w->ne[1]) continue;
        return QROX_MM_START+i;
    }
    return GGML_OP_MUL_MAT;
}
static int qrox_dense_key(struct qrox_stats *stats, const struct ggml_tensor *node) {
    const int64_t k=node->src[0]->ne[0], rows=node->src[0]->ne[1];
    const int64_t n=ggml_nrows(node->src[1]);
    if (k==3072 && rows==262144) {
        const int64_t prev=stats->nano_head_width;
        stats->nano_head_width=(!prev || prev==n) ? n : -1;
    }
    int shape=5;
    if ((k==2048 && rows==248320) || (k==3072 && rows==262144)) shape=0;
    else if (k==2048 && rows==12288) shape=1;
    else if (k==4096 && rows==2048) shape=2;
    else if (k==8192 || k==256) shape=3;
    else if (k==512 || (k==2048 && rows==512)) shape=4;
    else if (stats->split_q8) {
        for(int i=0;i<QROX_SHAPES;++i) {
            if(k==qrox_q8_shapes[i][0] && rows==qrox_q8_shapes[i][1]) { shape=6+i; break; }
        }
    }
    return QROX_DENSE_START+shape*QROX_WIDTHS+(n>=1 && n<QROX_WIDTHS?(int)n-1:QROX_WIDTHS-1);
}
static void qrox_report(const struct qrox_stats *stats) {
    const char *groups[]={"FUSED_SWIGLU","EXPERT_GATE_UP","EXPERT_DOWN"};
    const char *dense[]={"OUTPUT","QKV_GATE","OUT_PROJ","HC","SMALL","OTHER"};
    const char *batch[]={"B1","B2","B3","B4","B5","B6","B7","B8","B9_PLUS"};
    const struct qrox_io before=stats->io;
    const struct qrox_io after=before.valid ? qrox_io_snapshot() : before;
    fprintf(stderr,"QROX_GRAPH_BEGIN\n");
    if(before.valid) {
        const int *g=stats->placement[0], *d=stats->placement[1];
        fprintf(stderr,"QROX_BANKS %d %d %d %d %d %d\n",g[0],g[1],g[2],d[0],d[1],d[2]);
    }
    if(stats->nano_head_width)
        fprintf(stderr,"QROX_NANO_HEAD_WIDTH %lld\n",(long long)stats->nano_head_width);
    if(stats->advised) fprintf(stderr,"QROX_READAHEAD %d %d\n",stats->advised,stats->failed);
    if(after.valid && after.cpu_us>=before.cpu_us)
        fprintf(stderr,"QROX_CPU_US %llu\n",(unsigned long long)(after.cpu_us-before.cpu_us));
    if(after.valid && after.faults>=before.faults && after.reads>=before.reads) {
#if defined(__APPLE__)
        const char *units="pageins bytes";
#else
        const char *units="majflt inblock";
#endif
        fprintf(stderr,"QROX_IO %s %llu %llu\n",units,
                (unsigned long long)(after.faults-before.faults),
                (unsigned long long)(after.reads-before.reads));
    }
    for(int i=0;i<QROX_GROUPS;++i) if(stats->calls[i]) {
        if(i>=QROX_EXPERT_START) {
            const int j=i-QROX_EXPERT_START;
            fprintf(stderr,"QROX_OP %s_%s %d %lld\n",groups[j%3],
                    ggml_type_name((enum ggml_type)(j/3)),stats->calls[i],(long long)stats->us[i]);
        } else if(i>=QROX_MM_START) {
            const struct ggml_tensor *w=stats->weights[i-QROX_MM_START];
            fprintf(stderr,"QROX_OP MM_%s_%lldx%lld %d %lld\n",ggml_type_name(w->type),
                    (long long)w->ne[0],(long long)w->ne[1],stats->calls[i],(long long)stats->us[i]);
        } else if(i>=QROX_DENSE_START) {
            const int j=i-QROX_DENSE_START;
            if(j/QROX_WIDTHS>=6) {
                const int *dims=qrox_q8_shapes[j/QROX_WIDTHS-6];
                fprintf(stderr,"QROX_OP Q8_OTHER_%s@%dx%d %d %lld\n",batch[j%QROX_WIDTHS],
                        dims[0],dims[1],stats->calls[i],(long long)stats->us[i]);
            } else fprintf(stderr,"QROX_OP Q8_%s_%s %d %lld\n",dense[j/QROX_WIDTHS],batch[j%QROX_WIDTHS],
                    stats->calls[i],(long long)stats->us[i]);
        } else {
            fprintf(stderr,"QROX_OP %s %d %lld\n",
                    i<GGML_OP_COUNT?ggml_op_name((enum ggml_op)i):groups[i-GGML_OP_COUNT],
                    stats->calls[i], (long long)stats->us[i]);
        }
    }
    fprintf(stderr,"QROX_GRAPH_END\n");
}

#if defined(__APPLE__) || defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif
static bool qrox_readahead_enabled(void) {
    const char *v=getenv("QROX_READAHEAD");
    return v && !strcmp(v,"1");
}

// Large prompts route to most experts. Advise only complete interior pages.
static void qrox_read_next(const struct ggml_cgraph *g, int index, struct qrox_stats *stats) {
#if defined(__APPLE__) || defined(__linux__)
    for (int i=index+1;i<g->n_nodes;i++) {
        const struct ggml_tensor *n=g->nodes[i];
        if (n->op!=GGML_OP_MUL_MAT_ID || n->src[2]->ne[1]<128) continue;
        const struct ggml_tensor *w=n->src[0];
        if (!w->data || !w->buffer || !ggml_is_contiguous(w) ||
            strcmp(ggml_backend_buffer_name(w->buffer),"CPU_Mapped")!=0 ||
            w->ne[2]!=256 || !((w->ne[0]==2048 && w->ne[1]==512) ||
                              (w->ne[0]==512 && w->ne[1]==2048))) return;
        const long page=sysconf(_SC_PAGESIZE);
        if (page<=0) return;
        const uintptr_t p=(uintptr_t)w->data;
        const uintptr_t begin=(p+page-1)/page*page, end=(p+ggml_nbytes(w))/page*page;
        if (begin>=end) return;
        int rc=madvise((void *)begin,end-begin,MADV_WILLNEED);
        if (stats) {
            stats->advised++;
            stats->failed+=rc!=0;
        }
        return;
    }
#else
    (void)g; (void)index; (void)stats;
#endif
}

// During gate/up, request only the down matrices selected by this same router.
// The mapping may be shared with other tensors, so stay inside each expert.
static void qrox_read_down(const struct ggml_cgraph *g, int index, struct qrox_stats *stats) {
#if defined(__APPLE__) || defined(__linux__)
    const struct ggml_tensor *cur=g->nodes[index], *ids=cur->src[2];
    const struct ggml_tensor *up=cur->src[0];
    const bool nano=up->type==GGML_TYPE_MXFP4 && up->ne[0]==768 && up->ne[1]==4096 &&
        up->ne[2]>=10 && up->ne[2]<=512;
    if ((!nano && (up->ne[0]!=2048 || up->ne[1]!=512 || up->ne[2]!=256)) ||
        ids->type!=GGML_TYPE_I32 || ids->ne[0]!=(nano ? 10 : 8) || ids->ne[1]>8 ||
        !ids->data || !ggml_is_matrix(ids)) return;
    for (int i=index+1;i<g->n_nodes;i++) {
        const struct ggml_tensor *n=g->nodes[i];
        if (n->op!=GGML_OP_MUL_MAT_ID) continue;
        // Only the last gate/up operation immediately preceding down issues hints.
        const struct ggml_tensor *w=n->src[0];
        if (n->src[2]!=ids || w->ne[0]!=up->ne[1] || w->ne[1]!=up->ne[0] ||
            w->ne[2]!=up->ne[2] || (nano && w->type!=GGML_TYPE_MXFP4) ||
            !w->data || !w->buffer || !ggml_is_contiguous(w) ||
            strcmp(ggml_backend_buffer_name(w->buffer),"CPU_Mapped")!=0) return;
        const long page=sysconf(_SC_PAGESIZE);
        if (page<=0) return;
        bool seen[512]={false};
        for (int t=0;t<ids->ne[1];++t) for (int s=0;s<ids->ne[0];++s) {
            int32_t id;
            memcpy(&id,(const char *)ids->data+t*ids->nb[1]+s*ids->nb[0],sizeof(id));
            if (id<0 || id>=w->ne[2] || seen[id]) continue;
            seen[id]=true;
            const uintptr_t p=(uintptr_t)w->data+id*w->nb[2];
            const uintptr_t begin=(p+page-1)/page*page, end=(p+w->nb[2])/page*page;
            if (begin>=end) continue;
            int rc=madvise((void *)begin,end-begin,MADV_WILLNEED);
            if (stats) {
                stats->advised++;
                stats->failed+=rc!=0;
            }
        }
        return;
    }
#else
    (void)g; (void)index; (void)stats;
#endif
}

// Match the next projection by routing tensor. Workers use the already
// deduplicated up queue, so no separate pass over token IDs is needed.
static const struct ggml_tensor * qrox_pipeline_down(const struct ggml_cgraph *g, int index, bool prefill, int pair_limit) {
    const struct ggml_tensor *cur=g->nodes[index], *up=cur->src[0], *ids=cur->src[2];
    if (up->type!=GGML_TYPE_MXFP4 || up->ne[0]!=768 || up->ne[1]!=4096 ||
        up->ne[2]<10 || up->ne[2]>512 || ids->type!=GGML_TYPE_I32 ||
        ids->ne[0]!=10 || !ggml_is_matrix(ids)) return NULL;
    if (!(ids->ne[1]<=pair_limit || (ids->ne[1]>8 && prefill)) || !up->data || !up->buffer ||
        up->ne[3]!=1 || !ggml_is_contiguous(up) ||
        strcmp(ggml_backend_buffer_name(up->buffer),"CPU_Mapped")!=0) return NULL;
    for (int i=index+1;i<g->n_nodes;i++) {
        const struct ggml_tensor *n=g->nodes[i];
        if (n->op!=GGML_OP_MUL_MAT_ID) continue;
        const struct ggml_tensor *w=n->src[0];
        if (n->src[2]!=ids || w->type!=GGML_TYPE_MXFP4 || w->ne[0]!=4096 ||
            w->ne[1]!=768 || w->ne[2]!=up->ne[2] || w->ne[3]!=1 ||
            !w->data || !w->buffer || !ggml_is_contiguous(w) ||
            strcmp(ggml_backend_buffer_name(w->buffer),"CPU_Mapped")!=0) return NULL;
        return w;
    }
    return NULL;
}

// Overlap mapped Q8 reads with the current Nano expert pair. Stop at the
// next routed layer. Only immutable model tensors are eligible.
static void qrox_hint_dense(const struct ggml_cgraph *g, int index, struct qrox_stats *stats) {
#if defined(__APPLE__) || defined(__linux__)
    const struct ggml_tensor *up=g->nodes[index]->src[0];
    if (up->type!=GGML_TYPE_MXFP4 || up->ne[0]!=768 || up->ne[1]!=4096 ||
        up->ne[2]<10 || up->ne[2]>512 || g->nodes[index]->src[2]->ne[0]!=10 ||
        g->nodes[index]->src[2]->ne[1]<=1) return;
    const long page=sysconf(_SC_PAGESIZE);
    if (page<=0) return;
    for (int i=index+1;i<g->n_nodes;i++) {
        const struct ggml_tensor *n=g->nodes[i];
        if (n->op==GGML_OP_MUL_MAT_ID && n->src[0]->ne[0]!=4096) break;
        if (n->op!=GGML_OP_MUL_MAT) continue;
        const struct ggml_tensor *w=n->src[0];
        if (w->type!=GGML_TYPE_Q8_0 || !w->data || !w->buffer ||
            !ggml_is_matrix(w) || !ggml_is_contiguous(w) ||
            strcmp(ggml_backend_buffer_name(w->buffer),"CPU_Mapped")!=0) continue;
        const uintptr_t p=(uintptr_t)w->data;
        const uintptr_t first=(p+page-1)/page*page, end=(p+ggml_nbytes(w))/page*page;
        if (first>=end) continue;
        int rc=madvise((void *)first,end-first,MADV_WILLNEED);
        if (stats) {
            stats->advised++;
            stats->failed+=rc!=0;
        }
    }
#else
    (void)g; (void)index; (void)stats;
#endif
}
