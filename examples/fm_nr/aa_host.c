// SPDX-License-Identifier: GPL-3.0-or-later
/*
 * Runs c62dsp's receive noise suppression (apps/audio_fw/aa.c, aa_ns.c, aa_npu.c) on the
 * host, with Thinker's x86 executor in place of the NPU. Built and used by check_dsp.py.
 *
 *   aa_host model.bin strength gain_db rate in.s16 out.s16
 *
 * rate 8000: aa_rx_frame() on 80-sample frames; 48000: the whole chain, resamplers
 * included, on 480-sample frames (one channel). A trailing partial frame is dropped.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "aa.h"

static int8_t npu_mem[640 * 1024] __attribute__((aligned(64)));
static int8_t other_mem[256 * 1024] __attribute__((aligned(64)));
static int8_t model[1024 * 1024] __attribute__((aligned(64)));

int main(int argc, char **argv)
{
	const struct aa_npu_memory mem = { npu_mem, sizeof(npu_mem), other_mem, sizeof(other_mem) };
	struct aa_levels levels;
	int16_t pcm[AA_CODEC_FRAME];
	uint32_t e;

	if (argc != 7)
		return 2;
	FILE *fm = fopen(argv[1], "rb"), *fi = fopen(argv[5], "rb"), *fo = fopen(argv[6], "wb");
	if (!fm || !fi || !fo)
		return 2;
	size_t size = fread(model, 1, sizeof(model), fm);
	if ((e = aa_init(model, size, &mem)) != 0) {
		fprintf(stderr, "aa_init: %08x\n", e);
		return 3;
	}
	const enum aa_strength strength = (enum aa_strength)atoi(argv[2]);
	const float gain = powf(10.0f, (float)atof(argv[3]) / 10.0f);
	const int wide = atoi(argv[4]) == 48000;
	const size_t n = wide ? AA_CODEC_FRAME : AA_NS_FRAME;

	while (fread(pcm, 2, n, fi) == n) {
		e = wide ? aa_rx_process(pcm, 1, strength, gain, &levels)
			 : aa_rx_frame(pcm, pcm, strength, gain, &levels);
		if (e != 0) {
			fprintf(stderr, "run: %08x\n", e);
			return 4;
		}
		fwrite(pcm, 2, n, fo);
	}
	return fclose(fo) ? 5 : 0;
}
