#include <stdint.h>
struct qrox_span { uint32_t slot, start, end; };
#ifdef __cplusplus
extern "C"
#endif
uint32_t qrox_plan(uint32_t, uint32_t, uint32_t, uint32_t, struct qrox_span *);
