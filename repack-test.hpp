#include "ggml-backend.h"
#include <cstring>
#include <cstdlib>
static bool pack_type(enum ggml_type type) {
    if(type==GGML_TYPE_IQ4_XS) {
        const char *iq=std::getenv("QROX_IQ4");
        return iq && !std::strcmp(iq,"1");
    }
    const char *q6=std::getenv("QROX_Q6");
    if(q6 && !std::strcmp(q6,"only")) return type==GGML_TYPE_Q6_K;
    if(type==GGML_TYPE_Q6_K) return q6 && !std::strcmp(q6,"1");
    const char *q4=std::getenv("QROX_Q4");
    if(q4 && !std::strcmp(q4,"only")) return type==GGML_TYPE_Q4_K;
    return type==GGML_TYPE_Q5_K || (type==GGML_TYPE_Q4_K && q4 && !std::strcmp(q4,"1"));
}
static ggml_backend_buffer_t install_pack(ggml_context *ctx,ggml_tensor *&w) {
    auto reg=ggml_backend_cpu_reg();
    auto dev=ggml_backend_reg_dev_get(reg,0);
    auto extra=(ggml_backend_dev_get_extra_bufts_t)ggml_backend_reg_get_proc_address(reg,"ggml_backend_dev_get_extra_bufts");
    for(auto list=extra(dev);*list;list++) {
        if(strcmp(ggml_backend_buft_name(*list),"CPU_REPACK")) continue;
        ggml_set_no_alloc(ctx,true);
        auto *p=ggml_dup_tensor(ctx,w);
        ggml_set_no_alloc(ctx,false);
        auto buf=ggml_backend_buft_alloc_buffer(*list,ggml_backend_buft_get_alloc_size(*list,p)+128);
        if(!buf || ggml_backend_tensor_alloc(buf,p,ggml_backend_buffer_get_base(buf))!=GGML_STATUS_SUCCESS || !p->extra)
            std::abort();
        ggml_backend_tensor_set(p,w->data,0,ggml_nbytes(w));
        w=p;
        return buf;
    }
    std::abort();
}
