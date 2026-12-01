/* Run the stock denoiser (Thinker resource) call by call on Thinker's x86 executor.
 *   run_stock model.bin in.bin out.bin
 * in.bin: N x 12288 int8 (input "input", 1x16x3x256); out.bin: N x 8192 int8 (last output).
 * "<name>_history" inputs get the previous call's "<name>" output (zeros at first);
 * input 10 gets output 12 (the ConvTranspose state). Prints the I/O scales. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "thinker_api.h"
static size_t nbytes(tData *d) { size_t n = d->dtype_ & 0xF; for (uint32_t k = 0; k < d->shape_.ndim_; k++) n *= d->shape_.dims_[k]; return n; }
int main(int argc, char **argv) {
  FILE *f = fopen(argv[1], "rb"); fseek(f, 0, 2); long n = ftell(f); rewind(f);
  int8_t *res = aligned_alloc(64, (n + 63) & ~63); fread(res, 1, n, f); fclose(f);
  tInitialize(); tMemory plan[16]; int np = 0;
  if (tGetMemoryPlan(plan, &np, res, n)) return 1;
  for (int i = 0; i < np; i++) if (!plan[i].dptr_) plan[i].dptr_ = (uint64_t)(uintptr_t)aligned_alloc(64, (plan[i].size_ + 127) & ~63);
  tModelHandle m; tExecHandle h;
  if (tModelInit(&m, res, n, plan, np) || tCreateExecutor(m, &h, plan, np)) return 2;
  int ni = tGetInputCount(m), no = tGetOutputCount(m), map[32];
  static int8_t state[32][16384];
  for (int i = 0; i < ni; i++) {
    const char *in = tGetInputName(m, i); map[i] = -1;
    for (int o = 0; o < no; o++) { const char *on = tGetOutputName(m, o);
      if (strlen(in) > 8 && !strncmp(in, on, strlen(in) - 8) && !strcmp(in + strlen(in) - 8, "_history") && strlen(on) == strlen(in) - 8) map[i] = o; }
  }
  map[10] = 12;
  FILE *fi = fopen(argv[2], "rb"), *fo = fopen(argv[3], "wb");
  static int8_t buf[12288]; int calls = 0;
  while (fread(buf, 1, sizeof buf, fi) == sizeof buf) {
    for (int i = 0; i < ni; i++) { tData d; tGetInputInfo(h, i, &d);
      if (calls == 0 && i < 11) fprintf(stderr, "in %d %s scale %g -> out %d\n", i, tGetInputName(m, i), d.scale_, map[i]);
      d.dptr_ = i == 0 ? buf : state[i]; if (tSetInput(h, i, &d)) return 3; }
    if (tForward(h)) return 4;
    for (int i = 1; i < ni; i++) if (map[i] >= 0) { tData o; tGetOutput(h, map[i], &o); memcpy(state[i], o.dptr_, nbytes(&o)); }
    tData o; tGetOutput(h, no - 1, &o);
    if (calls == 0) fprintf(stderr, "out %s scale %g bytes %zu\n", tGetOutputName(m, no - 1), o.scale_, nbytes(&o));
    fwrite(o.dptr_, 1, nbytes(&o), fo); calls++;
  }
  fclose(fo); fprintf(stderr, "%d calls\n", calls); return 0;
}
