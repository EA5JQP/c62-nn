// SPDX-License-Identifier: GPL-3.0-or-later
/*
 * Streams a packed model on Thinker's x86 executor, one frame per call, the way the DSP will:
 * input 0 is the frame, inputs 1..n the states; the outputs are the result (y_bytes long)
 * and the n new states, in any order: state output "sK_out" goes back into input "sK_in"
 * (tpacker may reorder the outputs), requantized from the output's scale to the input's
 * (they may differ).
 *
 *   stream_x86 model.bin steps y_bytes x.bin y.bin
 *
 * x.bin: steps frames of int8, one after the other; y.bin gets steps results. Prints each
 * input's and output's scale.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "thinker/thinker.h"
#include "thinker/thinker_status.h"

#define MAXT 32

/* The input that output `o` feeds: "sK_out" -> the index of "sK_in"; -1 if none */
static int state_input(tModelHandle m, int nin, int o)
{
	const char *on = tGetOutputName(m, o);
	size_t n = strlen(on);

	if (n < 5 || strcmp(on + n - 4, "_out"))
		return -1;
	for (int i = 1; i < nin; i++) {
		const char *in = tGetInputName(m, i);

		if (strlen(in) == n - 1 && !strncmp(in, on, n - 4) && !strcmp(in + n - 4, "_in"))
			return i;
	}
	return -1;
}

static long nbytes(const tData *d)
{
	long n = d->dtype_ & 0xF;

	for (uint32_t i = 0; i < d->shape_.ndim_; i++)
		n *= d->shape_.dims_[i];
	return n;
}

static int8_t *load(const char *path, long *n)
{
	FILE *f = fopen(path, "rb");
	int8_t *p;

	if (!f)
		return NULL;
	fseek(f, 0, SEEK_END);
	*n = ftell(f);
	rewind(f);
	p = malloc(*n);
	if (fread(p, 1, *n, f) != (size_t)*n)
		return NULL;
	fclose(f);
	return p;
}

int main(int argc, char **argv)
{
	long msize, xsize, ysize;
	int steps, nin, nout, nmem = 0, yo = -1, ns = 0;
	tMemory mem[MAXT];
	tModelHandle model;
	tExecHandle ex;
	tData in[MAXT], out;
	int8_t *state[MAXT];

	if (argc != 6) {
		fprintf(stderr, "usage: %s model.bin steps y_bytes x.bin y.bin\n", argv[0]);
		return 2;
	}
	steps = atoi(argv[2]);
	ysize = atol(argv[3]);
	int8_t *res = load(argv[1], &msize), *x = load(argv[4], &xsize);
	FILE *fy = fopen(argv[5], "wb");

	if (!res || !x || !fy)
		return 2;
	if (tInitialize() || tGetMemoryPlan(mem, &nmem, res, msize))
		return 3;
	for (int i = 0; i < nmem; i++)
		if (!mem[i].dptr_)
			mem[i].dptr_ = (addr_type)(uintptr_t)aligned_alloc(64, (mem[i].size_ + 63) & ~63u);
	if (tModelInit(&model, res, msize, mem, nmem) || tCreateExecutor(model, &ex, mem, nmem))
		return 4;
	nin = tGetInputCount(model);
	nout = tGetOutputCount(model);
	for (int i = 0; i < nin; i++) {
		tGetInputInfo(ex, i, &in[i]);
		printf("input %d %s scale %g bytes %ld\n", i, tGetInputName(model, i), in[i].scale_, nbytes(&in[i]));
		if (i) {
			state[i] = aligned_alloc(64, (nbytes(&in[i]) + 63) & ~63L);
			memset(state[i], 0, nbytes(&in[i]));
		}
	}
	for (int i = 0; i < steps; i++) {
		in[0].dptr_ = x + (long)i * nbytes(&in[0]);
		tSetInput(ex, 0, &in[0]);
		for (int k = 1; k < nin; k++) {
			in[k].dptr_ = state[k];
			tSetInput(ex, k, &in[k]);
		}
		if (tForward(ex))
			return 5;
		for (int o = 0; o < nout; o++) {
			tGetOutput(ex, o, &out);
			if (i == 0)
				printf("output %d %s scale %g bytes %ld\n", o, tGetOutputName(model, o), out.scale_, nbytes(&out));
			ns = state_input(model, nin, o);
			if (ns < 0 && (yo < 0 || o == yo) && nbytes(&out) == ysize) {
				yo = o;
				fwrite(out.dptr_, 1, ysize, fy);
				continue;
			}
			if (ns < 1 || nbytes(&out) != nbytes(&in[ns]))
				return 6;
			/* requantize to the input's scale (scales are exponents: q = x * 2^scale) */
			float r = exp2f(in[ns].scale_ - out.scale_);
			const int8_t *s = out.dptr_;
			for (long k = 0; k < nbytes(&out); k++) {
				float v = floorf(s[k] * r + 0.5f);
				state[ns][k] = v > 127 ? 127 : v < -128 ? -128 : (int8_t)v;
			}
		}
	}
	fclose(fy);
	return 0;
}
