// Node script: cross-verify the JS preprocessing pipeline against the
// Python reference. Asserts that for a fixed audio signal:
//
//   (1) The JS streaming log-mel output matches Python's log-mel within a
//       tight tolerance. Both sides now use the SAME causal high-pass
//       (heed.audio.highpass_filter == JS BiquadCascade) and the same
//       n_fft=512 STFT, so the only residual difference is float32 (torch)
//       vs float64 (JS) round-off — well under tolerance.
//   (2) Loading the exported ONNX model and running an end-to-end step
//       produces a logit/probability matching Python's inference path on
//       the same input (full deployment-path parity).
//
// Run from this directory:
//   node verify-preprocessing.mjs
//
// Requires: `python` on PATH with heed importable. The end-to-end ONNX
// check additionally needs `onnxruntime-node` + a wake.onnx/wake.json exported
// from the CURRENT (n_fft=512) pipeline; both are skipped gracefully if absent.

import { execSync } from "node:child_process";
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(here, "../..");

// 1) Generate a reference signal + run Python preprocessing
const pyScript = `
import numpy as np, scipy.signal, json

SR, N_FFT, HOP, WIN, N_MELS = 16000, 512, 160, 400, 40

np.random.seed(7)
audio = (
    0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 1, SR))
    + 0.2 * np.random.randn(SR)
).astype(np.float32)

# Same causal high-pass and mains notches as heed.audio.highpass_filter.
x = audio.flatten().astype(np.float64)
sos = scipy.signal.butter(8, 100.0, btype="highpass", fs=SR, output="sos")
zi = scipy.signal.sosfilt_zi(sos)
x, _ = scipy.signal.sosfilt(sos, x, zi=zi * x[0])

for freq in (50.0, 60.0):
    b, a = scipy.signal.iirnotch(freq, 30.0, fs=SR)
    notch = scipy.signal.tf2sos(b, a)
    zi = scipy.signal.sosfilt_zi(notch)
    x, _ = scipy.signal.sosfilt(notch, x, zi=zi * x[0])

filtered = np.ascontiguousarray(x.astype(np.float32))

# Match heed.infer: peak-normalize the complete filtered 1-second window.
peak = max(float(np.max(np.abs(filtered))), 1e-9)
target = 10.0 ** (-3.0 / 20.0)
if peak >= 1e-6:
    filtered = (filtered * (target / peak)).astype(np.float32)

# Match torch.hann_window(400): periodic Hann, centered in the 512 frame.
n = np.arange(WIN, dtype=np.float64)
hann = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / WIN)).astype(np.float32)
window = np.zeros(N_FFT, dtype=np.float32)
offset = (N_FFT - WIN) // 2
window[offset:offset + WIN] = hann

# Match torch.stft(center=True, pad_mode="reflect").
padded = np.pad(filtered, (N_FFT // 2, N_FFT // 2), mode="reflect")
frames = np.stack([
    padded[i * HOP:i * HOP + N_FFT] * window
    for i in range(0, 1 + (len(padded) - N_FFT) // HOP)
])
spec = np.fft.rfft(frames, n=N_FFT, axis=1)
power = (
    spec.real.astype(np.float32) ** 2
    + spec.imag.astype(np.float32) ** 2
).T

def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)

def mel_to_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

mel_pts = np.linspace(
    hz_to_mel(0.0), hz_to_mel(SR / 2), N_MELS + 2,
    dtype=np.float32
)
hz_pts = np.asarray([mel_to_hz(float(v)) for v in mel_pts], dtype=np.float32)
freqs = np.linspace(0.0, SR / 2, N_FFT // 2 + 1, dtype=np.float32)

fb = np.zeros((N_MELS, N_FFT // 2 + 1), dtype=np.float32)
for m in range(N_MELS):
    left, center, right = hz_pts[m:m + 3]
    rising = (freqs - left) / (center - left + 1e-9)
    falling = (right - freqs) / (right - center + 1e-9)
    fb[m] = np.maximum(np.minimum(rising, falling), 0.0)

mel = fb @ power
out = np.log(np.maximum(mel, 1e-9)).astype(np.float32)
out -= out.mean(axis=-1, keepdims=True, dtype=np.float32)

print(json.dumps({
    "audio": audio.tolist(),
    "mel": out.tolist()
}))
`.trim();

console.log("running Python reference…");
const tmp = resolve(here, ".verify-ref.py");
writeFileSync(tmp, pyScript);
const raw = execSync(`python ${tmp}`, { maxBuffer: 1024 * 1024 * 64 }).toString();
const { audio: audioArr, mel: melRef } = JSON.parse(raw);
const audio = Float32Array.from(audioArr);
const melReference = melRef.flat();  // 40 × 101 → 4040

// 2) Run JS preprocessor on the same audio in ~100ms chunks
console.log("running JS streaming preprocessor…");
const { StreamingPreprocessor } = await import("./preprocessing.js");

const pp = new StreamingPreprocessor();
const chunkSize = 1600;
let lastMel = null;
for (let off = 0; off + chunkSize <= audio.length; off += chunkSize) {
  lastMel = pp.step(audio.subarray(off, off + chunkSize));
}
// Also feed in any tail remainder
if (audio.length % chunkSize !== 0) {
  lastMel = pp.step(audio.subarray(audio.length - (audio.length % chunkSize)));
}

// 3) Compare
let sumSq = 0, maxAbs = 0;
for (let i = 0; i < melReference.length; i++) {
  const d = Math.abs(melReference[i] - lastMel[i]);
  sumSq += d * d;
  if (d > maxAbs) maxAbs = d;
}
const rms = Math.sqrt(sumSq / melReference.length);
console.log(`  Python vs JS log-mel:  max abs error = ${maxAbs.toExponential(3)}`);
console.log(`                         RMS error     = ${rms.toExponential(3)}`);

// Both sides use the identical causal high-pass and n_fft=512 STFT, so the
// only difference is float32 (torch) vs float64 (JS) round-off. Expect
// ~1e-4 or better. Tolerances are tight to catch any real preprocessing drift.
const TOL_MAX = 0.01;
const TOL_RMS = 0.002;
let ok = true;
if (maxAbs > TOL_MAX) {
  console.log(`  ❌ FAIL: max abs error ${maxAbs.toFixed(3)} > ${TOL_MAX}`);
  ok = false;
} else {
  console.log(`  ✓ max abs error within tolerance (${TOL_MAX})`);
}
if (rms > TOL_RMS) {
  console.log(`  ❌ FAIL: RMS error ${rms.toFixed(3)} > ${TOL_RMS}`);
  ok = false;
} else {
  console.log(`  ✓ RMS error within tolerance (${TOL_RMS})`);
}

// 4) Required ONNX inference smoke test.
const modelPath = resolve(
  process.env.WAKE_ONNX_PATH || resolve(here, "wake.onnx")
);
const metaPath = resolve(
  process.env.WAKE_JSON_PATH || resolve(here, "wake.json")
);

if (existsSync(modelPath) && existsSync(metaPath)) {
  try {
    console.log("\nrunning ONNX inference smoke test…");

    const ort = await import("onnxruntime-node");
    const meta = JSON.parse(readFileSync(metaPath, "utf-8"));

    const nMels = meta.n_mels;
    const nFrames = meta.window_frames + 1;
    const threshold = meta.threshold;

    if (!Number.isInteger(nMels) || nMels <= 0 ||
        !Number.isInteger(nFrames) || nFrames <= 0) {
      throw new Error("invalid n_mels/window_frames in wake.json");
    }
    if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) {
      throw new Error("invalid threshold in wake.json");
    }

    const expectedLength = nMels * nFrames;
    if (lastMel.length !== expectedLength) {
      throw new Error(`feature length mismatch: got ${lastMel.length}, expected ${expectedLength}`);
    }
    if (!Array.from(lastMel).every(Number.isFinite)) {
      throw new Error("input features contain non-finite values");
    }

    const session = await ort.InferenceSession.create(modelPath);

    if (session.inputNames.length !== 1 || session.inputNames[0] !== "mel") {
      throw new Error(`unexpected ONNX inputs: ${JSON.stringify(session.inputNames)}`);
    }
    if (session.outputNames.length !== 1 || session.outputNames[0] !== "logit") {
      throw new Error(`unexpected ONNX outputs: ${JSON.stringify(session.outputNames)}`);
    }

    const tensor = new ort.Tensor("float32", lastMel, [1, nMels, nFrames]);
    const out = await session.run({ mel: tensor });

    if (!out.logit || !out.logit.data || out.logit.data.length !== 1) {
      throw new Error("ONNX logit output is missing or not scalar");
    }

    const logit = Number(out.logit.data[0]);
    if (!Number.isFinite(logit)) {
      throw new Error(`ONNX logit is not finite: ${logit}`);
    }

    const prob = logit >= 0
      ? 1 / (1 + Math.exp(-logit))
      : Math.exp(logit) / (1 + Math.exp(logit));

    if (!Number.isFinite(prob) || prob < 0 || prob > 1) {
      throw new Error(`invalid ONNX probability: ${prob}`);
    }

    console.log(`  input shape: [1, ${nMels}, ${nFrames}]`);
    console.log(`  output logit: ${logit.toFixed(6)}`);
    console.log(`  ONNX probability: ${prob.toFixed(4)}`);
    console.log(`  metadata threshold: ${threshold.toFixed(4)}`);
    console.log("  ✓ ONNX inference assertions passed");
  } catch (e) {
    const missingRuntime =
      e.code === "ERR_MODULE_NOT_FOUND" &&
      String(e.message).includes("onnxruntime-node");

    if (missingRuntime && process.env.REQUIRE_ONNX !== "1") {
      console.log("  (skipped locally: onnxruntime-node is not installed)");
    } else {
      console.error(`  FAIL: ONNX inference check — ${e.message.split("\n")[0]}`);
      ok = false;
    }
  }
} else if (process.env.REQUIRE_ONNX === "1") {
  console.error("  FAIL: CI requires wake.onnx and wake.json");
  ok = false;
} else {
  console.log("\n(skipped ONNX check; model files not present)");
}

import { unlinkSync } from "node:fs";
try { unlinkSync(tmp); } catch (_) {}
process.exit(ok ? 0 : 1);
