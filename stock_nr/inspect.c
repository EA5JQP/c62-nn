#include <stdio.h>
#include <stdlib.h>
#include "thinker_api.h"
int main(int c, char **v) {
  FILE *f = fopen(v[1], "rb"); fseek(f, 0, 2); long n = ftell(f); rewind(f);
  int8_t *res = malloc(n); fread(res, 1, n, f); fclose(f);
  tInitialize();
  int np = 0; tMemory plan[16];
  int st = tGetMemoryPlan(plan, &np, res, n);
  printf("tGetMemoryPlan %d, %d blocks\n", st, np);
  for (int i = 0; i < np; i++) { printf("  block %d: dev_type %d, %u bytes\n", i, plan[i].dev_type_, plan[i].size_);
    plan[i].dptr_ = (uint64_t)(uintptr_t)aligned_alloc(64, (plan[i].size_ + 63) & ~63); }
  tModelHandle m; st = tModelInit(&m, res, n, plan, np); printf("tModelInit %d\n", st);
  for (int i = 0; i < tGetInputCount(m); i++) { tShape s = tGetInputShape(m, i);
    printf("  input %d %-28s dtype %d shape", i, tGetInputName(m, i), tGetInputDataType(m, i));
    for (int k = 0; k < s.ndim_; k++) printf(" %u", s.dims_[k]); printf("\n"); }
  for (int i = 0; i < tGetOutputCount(m); i++) { tShape s = tGetOutputShape(m, i);
    printf("  output %d %-27s dtype %d shape", i, tGetOutputName(m, i), tGetOutputDataType(m, i));
    for (int k = 0; k < s.ndim_; k++) printf(" %u", s.dims_[k]); printf("\n"); }
  return 0;
}
