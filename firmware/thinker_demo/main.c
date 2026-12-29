/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * SPDX-FileCopyrightText: 2026 EA5JQP
 */
/*
 * A neural network on the NPU with Thinker: the model and test inputs that
 * nn.sh made (nn_data.S) go through Thinker's executor once each.
 * No XOS: main() runs them and then spins.
 *
 * Results in HiFi4 Data RAM 1 at 0x5FEBF200 (AP 0x280BF200), read over SWD
 * by check_npu.sh, which compares the outputs with Thinker's x86 executor's
 * (out/output_N.bin):
 *   [0]  0x7E570000 done, 0x7E57EEnn failed at step nn (status in [1])
 *   [1]  Thinker status of the failed step (0 = T_SUCCESS)
 *   [2]  number of inputs   [3] output size in bytes
 *   [4]  NPU working memory used (Data RAM 1)   [5] PSRAM used
 *   [6]  cycles of the fastest tForward   [7] of the slowest
 *   [8]  0: [16...] holds the outputs, one after the other;
 *        1: they don't fit, [16 + n] is the FNV-1a hash of output n
 *   [9]  1 in stream mode (NN_STREAM): inputs are consecutive frames, the
 *        model's inputs 1.. are states, fed back from its outputs other than
 *        the result (the first one NN_YBYTES long that is not a state): output "sK_out" into input
 *        "sK_in", requantized to the input's scale: as examples/fm_nr/stream_x86.c
 *   [10] cycles of the first call (set inputs, tForward, outputs, states)
 *   [11] fastest whole call after the first   [12] slowest
 *   [13] sum of tForward cycles after the first (mean = [13] / ([2] - 1))
 *   [14] number of model inputs   [15] number of model outputs
 * DIAG0 (tools/jlink_diag.sh): 0x7E57000N at step N, then the same as [0].
 *
 * Thinker's memory plan: areas of type 2 must be NPU-reachable: HiFi4 Data
 * RAM 1 from 0x5FE00000 (NPU address 0). c62dsp's c62_dsp.ld keeps
 * 0x5FE00000-0x5FEA0000 (640KB) free for NPU working memory (its
 * .sharedmem sections, LUNA's own, start at 0x5FEA0000); the others go in
 * PSRAM.
 */
#include <stdint.h>
#include <string.h>

#include "ClockManager.h"
#include "c62_diag.h"
#include "luna.h"
#include "thinker/thinker.h"
#include "thinker/thinker_status.h"

#define RESULTS     ((volatile uint32_t *)0x5FEBF200u)
#define OUT_WORDS   16
#define OUT_BYTES   (4 * 240)                 /* room for raw outputs */
#define SHARE_BASE  ((int8_t *)0x5FE00000u)   /* NPU working memory */
#define SHARE_SIZE  (640 * 1024)
#define PSRAM_SIZE  (256 * 1024)

extern const int8_t nn_model[], nn_model_end[], nn_inputs[], nn_inputs_end[];

static int8_t psram_buf[PSRAM_SIZE] __attribute__((aligned(64)));
static int8_t input_buf[16384] __attribute__((aligned(64)));

#define MAXIO 16
static int8_t state_buf[MAXIO][4096] __attribute__((aligned(64)));

#if !defined(__clang__) && !defined(__XCC__)
/* GCC (newlib): Cadence's C library has vectorized memset/memcpy under these
   names, which the prebuilt libluna calls; newlib's do the same job. */
void *__vec_memset(void *d, int c, size_t n) { return memset(d, c, n); }
void *__vec_memcpy(void *d, const void *s, size_t n) { return memcpy(d, s, n); }
#endif

/* Thinker moves data between PSRAM and the NPU's memory with these. The
   SDK's opicpy uses the DMA controller, waiting for its interrupt; this demo
   runs without XOS and interrupts, so it copies with the CPU, as opicpy does
   on FPGA builds. A CPU copy from PSRAM (cached) into Data RAM 1 is
   coherent; the NPU never reads PSRAM. */
void dma_cpy_async(int chn, void *dst, void *src, int32_t size)
{
	(void)chn;
	memcpy(dst, src, size);
}

void dma_wait_complete(int chn)
{
	(void)chn;
}

void opi_psram_cpy_out(void *dst, void *src, int32_t size)
{
	memcpy(dst, src, size);
}

static uint32_t ccount(void)
{
	uint32_t c;

	__asm__ volatile("rsr.ccount %0" : "=a"(c));
	return c;
}

static void step(uint32_t n)
{
	c62_diag0(0x7E570000u | n);
}

static int fail(uint32_t n, int status)
{
	RESULTS[1] = (uint32_t)status;
	RESULTS[0] = 0x7E57EE00u | n;
	c62_diag0(0x7E57EE00u | n);
	return -1;
}

static uint32_t fnv1a(const uint8_t *p, uint32_t n)
{
	uint32_t h = 2166136261u;

	while (n--)
		h = (h ^ *p++) * 16777619u;
	return h;
}

static uint32_t tbytes(const tData *d)
{
	uint32_t n = d->dtype_ & 0xF;

	for (uint32_t i = 0; i < d->shape_.ndim_; i++)
		n *= d->shape_.dims_[i];
	return n;
}

/* Thinker's scales are powers of two given as their exponent (q = x * 2^scale), stored
   as a float with an integer value; decoded from its bits, without the FPU. */
static int scale_exp(float f)
{
	union { float f; uint32_t u; } v = { f };
	int e = (int)((v.u >> 23) & 0xFF) - 127;
	int m;

	if (e < 0)
		return 0;
	m = (int)(((v.u & 0x7FFFFFu) | 0x800000u) >> (23 - e));
	return (v.u >> 31) ? -m : m;
}

#ifdef NN_STREAM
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
#endif

/* state = round(out * 2^(in_scale - out_scale)), saturated: floor(x * r + 0.5) */
static void requant(int8_t *dst, const int8_t *src, uint32_t n, int d)
{
	for (uint32_t k = 0; k < n; k++) {
		int32_t v = src[k];

		if (d >= 0)
			v <<= d;
		else
			v = (v + (1 << (-d - 1))) >> -d;
		dst[k] = v > 127 ? 127 : v < -128 ? -128 : (int8_t)v;
	}
}

static int run(void)
{
	tMemory mem[16];
	int32_t nmem = 0;
	uint32_t used_share = 0, used_psram = 0, tmin = ~0u, tmax = 0;
	tModelHandle model;
	tExecHandle exec;
	tData in, out;
	const uint32_t model_size = (uint32_t)(nn_model_end - nn_model);
	int i, n, st;

	step(1);
	if ((st = tInitialize()) != T_SUCCESS)
		return fail(1, st);
	step(2);
	if ((st = tGetMemoryPlan(mem, &nmem, nn_model, model_size)) != T_SUCCESS)
		return fail(2, st);
	for (i = 0; i < nmem; i++) {
		uint32_t sz = (mem[i].size_ + 63) & ~63u;

		if (mem[i].dptr_ && mem[i].dev_type_ == 2) {
			/* Constant data already in place, inside the model resource
			   (tpacker -m params:share-mem): in PSRAM, which the NPU can't
			   read. Copy it into NPU memory. */
			if (used_share + sz > SHARE_SIZE)
				return fail(3, (int)mem[i].size_);
			memcpy(SHARE_BASE + used_share, (const void *)(uintptr_t)mem[i].dptr_, mem[i].size_);
			mem[i].dptr_ = (addr_type)(uintptr_t)(SHARE_BASE + used_share);
			used_share += sz;
			continue;
		}
		if (mem[i].dptr_)
			continue;
		if (mem[i].dev_type_ == 2) {
			if (used_share + sz > SHARE_SIZE)
				return fail(3, (int)mem[i].size_);
			mem[i].dptr_ = (addr_type)(uintptr_t)(SHARE_BASE + used_share);
			used_share += sz;
		} else {
			if (used_psram + sz > PSRAM_SIZE)
				return fail(4, (int)mem[i].size_);
			mem[i].dptr_ = (addr_type)(uintptr_t)(psram_buf + used_psram);
			used_psram += sz;
		}
	}
	RESULTS[4] = used_share;
	RESULTS[5] = used_psram;
	step(5);
	if ((st = tModelInit(&model, (int8_t *)nn_model, model_size, mem, nmem)) != T_SUCCESS)
		return fail(5, st);
	step(6);
	if ((st = tCreateExecutor(model, &exec, mem, nmem)) != T_SUCCESS)
		return fail(6, st);

	/* Each input: as many bytes as the model's input has elements */
	if ((st = tGetInputInfo(exec, 0, &in)) != T_SUCCESS)
		return fail(7, st);
	uint32_t in_size = 1;
	for (i = 0; i < in.shape_.ndim_; i++)
		in_size *= in.shape_.dims_[i];
	in_size *= (in.dtype_ & 0xF);
	if (in_size > sizeof(input_buf) || in_size * NN_COUNT != (uint32_t)(nn_inputs_end - nn_inputs))
		return fail(8, (int)in_size);

	int nin = tGetInputCount(model), nout = tGetOutputCount(model);
	tData sin[MAXIO];
	int sexp[MAXIO];
	uint32_t cmin = ~0u, cmax = 0, tsum = 0;

	RESULTS[14] = (uint32_t)nin;
	RESULTS[15] = (uint32_t)nout;
#ifdef NN_STREAM
	if (nin > MAXIO || nout != nin)
		return fail(12, nin);
	for (i = 1; i < nin; i++) {
		if ((st = tGetInputInfo(exec, i, &sin[i])) != T_SUCCESS)
			return fail(12, st);
		if (tbytes(&sin[i]) > sizeof(state_buf[i]))
			return fail(12, (int)tbytes(&sin[i]));
		memset(state_buf[i], 0, tbytes(&sin[i]));
		sexp[i] = scale_exp(sin[i].scale_);
	}
	RESULTS[9] = 1;
#else
	(void)sin;
	(void)sexp;
	if (nin != 1)
		return fail(12, nin);
#endif

	uint32_t out_size = 0;
	for (n = 0; n < NN_COUNT; n++) {
		memcpy(input_buf, nn_inputs + n * in_size, in_size);
		uint32_t c0 = ccount();
		in.dptr_ = input_buf;
		if ((st = tSetInput(exec, 0, &in)) != T_SUCCESS)
			return fail(9, st);
#ifdef NN_STREAM
		for (i = 1; i < nin; i++) {
			sin[i].dptr_ = state_buf[i];
			if ((st = tSetInput(exec, i, &sin[i])) != T_SUCCESS)
				return fail(9, st);
		}
#endif
		uint32_t t0 = ccount();
		st = tForward(exec);
		uint32_t t = ccount() - t0;
		if (st != T_SUCCESS)
			return fail(10, st);
		tmin = t < tmin ? t : tmin;
		tmax = t > tmax ? t : tmax;
#ifdef NN_STREAM
		int yo = -1, ns = 0;

		for (i = 0; i < nout; i++) {
			tData so;

			if ((st = tGetOutput(exec, i, &so)) != T_SUCCESS)
				return fail(11, st);
			ns = state_input(model, nin, i);
			if (ns < 0 && yo < 0 && tbytes(&so) == NN_YBYTES) {
				yo = i;
				out = so;
				continue;
			}
			if (ns < 1 || tbytes(&so) != tbytes(&sin[ns]))
				return fail(13, i);
			requant(state_buf[ns], (const int8_t *)so.dptr_, tbytes(&so),
				sexp[ns] - scale_exp(so.scale_));
		}
		if (yo < 0)
			return fail(13, NN_YBYTES);
#else
		if ((st = tGetOutput(exec, 0, &out)) != T_SUCCESS)
			return fail(11, st);
#endif
		uint32_t c = ccount() - c0;
		if (n == 0) {
			RESULTS[10] = c;
		} else {
			cmin = c < cmin ? c : cmin;
			cmax = c > cmax ? c : cmax;
			tsum += t;
		}
		out_size = tbytes(&out);
		if (NN_COUNT * out_size <= OUT_BYTES) {
			/* outputs one after the other, from word 16 on */
			for (i = 0; i < (int)out_size; i++)
				((volatile uint8_t *)&RESULTS[OUT_WORDS])[n * out_size + i] =
					((const uint8_t *)out.dptr_)[i];
		} else {
			RESULTS[8] = 1;
			RESULTS[OUT_WORDS + n] = fnv1a((const uint8_t *)out.dptr_, out_size);
		}
	}
	RESULTS[2] = NN_COUNT;
	RESULTS[3] = out_size;
	RESULTS[6] = tmin;
	RESULTS[7] = tmax;
	RESULTS[11] = cmin;
	RESULTS[12] = cmax;
	RESULTS[13] = tsum;
	RESULTS[1] = 0;
	RESULTS[0] = 0x7E570000u;
	c62_diag0(0x7E570000u);
	return 0;
}

int main(void)
{
	for (int i = 0; i < 256; i++)
		RESULTS[i] = 0;
	step(0);

	/* As in the vendor CP startup: NPU clock on, NPU out of reset */
	__HAL_CRM_NPU_CLK_ENABLE();
	if (IP_SYSCTRL->REG_SW_RESET_NPU.all)
		IP_SYSCTRL->REG_SW_RESET_NPU.all = 0;
	luna_init();

	run();
	for (;;)
		;
}
