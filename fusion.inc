#ifdef QROX_FUSION
// Fuse split expert projections only when neither intermediate escapes the graph.
if (node->op == GGML_OP_MUL_MAT_ID && node_n+2 < cgraph->n_nodes && params->nth <= 256) {
    struct ggml_tensor *other = cgraph->nodes[node_n+1];
    struct ggml_tensor *dst = cgraph->nodes[node_n+2];
    const enum ggml_op ops[] = {GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU};
    const int outputs[] = {node_n+2};
    if (ggml_can_fuse_subgraph(cgraph,node_n,3,ops,outputs,1) &&
        ggml_get_glu_op(dst) == GGML_GLU_OP_SWIGLU &&
        ((dst->src[0]==node && dst->src[1]==other) || (dst->src[1]==node && dst->src[0]==other)) &&
        node->src[1]==other->src[1] && node->src[2]==other->src[2] &&
        !node->src[3] && !other->src[3]) {
        const struct ggml_tensor *gate=dst->src[0]->src[0], *up=dst->src[1]->src[0];
        const struct ggml_tensor *x=node->src[1], *ids=node->src[2];
        const enum ggml_type qt=gate->type;
        if (!gate->extra && !up->extra && up->type==qt &&
            (qt==GGML_TYPE_IQ4_XS || qt==GGML_TYPE_Q4_K || qt==GGML_TYPE_Q5_K) &&
            gate->ne[0]==2048 && gate->ne[1]==512 && gate->ne[2]==256 && gate->ne[3]==1 &&
            ggml_are_same_shape(gate,up) && ggml_is_contiguous(gate) && ggml_is_contiguous(up) &&
            x->type==GGML_TYPE_F32 && x->ne[1]==1 && x->ne[2]<=8 && x->ne[3]==1 &&
            x->nb[0]==4 && ids->ne[0]==8 && ids->type==GGML_TYPE_I32 &&
            dst->type==GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
            dst->data!=x->data && !dst->view_src) {
            struct qrox_span spans[64];
            const uint32_t n=qrox_plan(512,x->ne[2],params->ith,params->nth,spans);
            _Alignas(64) unsigned char scratch[4096];
            _Alignas(64) float a[512], b[512];
            int last=-1;
            for (uint32_t i=0;i<n;++i) {
                const struct qrox_span s=spans[i];
                const int t=s.slot/8;
                int32_t e;
                memcpy(&e,(char*)ids->data+t*ids->nb[1]+(s.slot%8)*ids->nb[0],4);
                float *out=(float*)dst->data+s.slot*512+s.start;
                if (e==-1) {
                    memset(out,0,(s.end-s.start)*sizeof(float));
                    continue;
                }
                GGML_ASSERT(e>=0 && e<256);
                if (last!=t) {
                    type_traits_cpu[GGML_TYPE_Q8_K].from_float((float*)((char*)x->data+t*x->nb[2]),scratch,2048);
                    last=t;
                }
                for (uint32_t r=s.start;r<s.end;++r) {
                    size_t off=e*gate->nb[2]+r*gate->nb[1];
                    type_traits_cpu[qt].vec_dot(2048,a+r-s.start,0,(char*)gate->data+off,0,scratch,0,1);
                    type_traits_cpu[qt].vec_dot(2048,b+r-s.start,0,(char*)up->data+off,0,scratch,0,1);
                }
                ggml_vec_swiglu_f32(s.end-s.start,out,a,b);
            }
            return 2;
        }
    }
}

#endif
