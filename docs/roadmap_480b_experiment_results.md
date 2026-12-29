# Qwen3-Coder-480B-A35B — 6 Matematiksel, CUDA & Donanım Deneyi Tam Sonuç Raporu

**Tarih:** 29.12.2026  
**Donanım:** NVIDIA GeForce RTX 3060 (12 GB VRAM) · 32 GB RAM · AMD Ryzen 7 5700X · NVMe SSD  
**Ortam:** PyTorch `2.6.0+cu124` · `gguf` · `llama.cpp`  
**Model Anatomisi (`Qwen3-Coder-480B-A35B-Instruct`, 4 parça, `174.66 GB`):**
- **Uzman Dışı Çekirdek (Attention + Embedding + Output + 62 Router + Norm):** **`5.21 GB` (`4.86 GiB`)** → RTX 3060 `12 GB` VRAM'e tamamen sığar (`~6–7 GB` boş VRAM kalır).
- **Uzman Ağırlıkları (`62 katman × 160 uzman × 3 matris [gate, up, down]` = `468.08B` parametre):** **`169.44 GB` (`157.80 GiB`)** (`17.08 MB/uzman`; `Top-4` soğuk okuma = `68.3 MB/katman`, toplam `4.24 GB/token`).

---

## Özet Karşılaştırma Tablosu (1–6. Deneyler)

| # | Teknik | Sonuç / Karar | Ana Metrikler | Kayıtlı Veri |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Eckart-Young-Mirsky SVD** (`W_ortak + Rank-r`) | **Kısmi (Yalnızca Uç Katmanlar)** | `W_ortak` $R^2 = 0.63\text{–}0.80\%$ (uzmanlar dik, cos `0.0003`). `blk.0–1` düşük rank (`blk.1 R128 = 1.0000`), orta gövde `blk.5–50` tam rank (`blk.45 R128 = 0.4460`). | [exp1_svd_results.json](file:///C:/model_lab/exp1_svd_results.json) |
| **2** | **Walsh-Hadamard (FWHT `H_256`)** | **KESİN KAZANAN (Ön İşlem)** | `blk.0 down`: $\mu: 160.1 \to 7.49$, kurtosis $1076.7 \to 0.98$; `2-bit` hata **`-%58.2`**, SwiGLU cos `0.846 → 0.994`; `1.58-bit` SwiGLU `0.801 → 0.987`. CUDA maliyeti **`0.025–0.040 ms`**. | [exp2_hadamard_results.json](file:///C:/model_lab/exp2_hadamard_results.json) |
| **3** | **Tensor-Train / MPO** | **ELENDİ** | `r=64` (`17.7 GB` INT4) cos `0.366`, SwiGLU `0.537`; `r=160` (`108.6 GB`) bile `0.743`. CUDA `einsum` yoğun FP16'dan **`3x–24x` yavaş**. | [exp3_tt_mpo_results.json](file:///C:/model_lab/exp3_tt_mpo_results.json) |
| **4** | **JL Yönlendirici & Spekülatif Öngörü** | **JL ELENDİ / ÖNGÖRÜ KAZANDI** | Rastgele JL (`k=512`) yalnızca `%12.6` `recall@4` + `2x` yavaş. Tam router (`244 MB` toplam) RTX 3060'ta **`24.9 μs`**. `h_L @ W_router[L+1]^T` ile `Prefetch-8` isabeti **`%97.2–99.7`**. | [exp4_jl_router_results.json](file:///C:/model_lab/exp4_jl_router_results.json) |
| **5 + 6B** | **VP-Hadamard + Residual VQ (`VQ-LUT`)** | **SIKIŞTIRMA KAZANANI** | Skaler nicemlemeyi her bitte geçti. Sıfır ek bitli **Varyans Korumalı (VP)** ölçekleme ile SwiGLU L2 hatası **`3x` düştü**: `1.06 bpw` (`62.2 GB`) cos **`0.978`** (`err 0.234`), `1.56 bpw` (`91.4 GB`) cos **`0.990`** (`err 0.159`), `2.06 bpw` (`120.7 GB`) cos **`0.995`** (`err 0.103`). | [exp5_rvq_lut_results.json](file:///C:/model_lab/exp5_rvq_lut_results.json) |
| **6C + 6D** | **Async Direct-I/O (`QD=4`) + Sistolik Batch** | **SIFIR KAYIPLI HIZ KAZANANI** | Gerçek NVMe Direct-I/O: `QD=1` `2049 MB/s` (`0.48 t/s` — mevcut `0.52 t/s` tavanı) → `QD=4` **`3434 MB/s` (`+67.6%`)**. Sistolik batch: `1 tok: 0.44–0.50 t/s` → `32 tok: 1.31 t/s` → `62 tok: 1.98 t/s` → **`127 tok: 3.27 t/s` (`6.5x`)**. | [exp6_hardware_hybrid_results.json](file:///C:/model_lab/exp6_hardware_hybrid_results.json) |

---

## Temel Bilimsel Bulgular

### 1. Shannon Hız-Bozulma Duvarı (`44 GB` Altına Neden Sıfır Kayıpla İnilemiyor?)
- **Deney 1 (`160×160` Gram Matrisi):** `160` uzman birbirine neredeyse tam diktir (`kosinüs = 0.00001–0.00142`), ortak iskelet $W_{\text{ortak}}$ varyansın yalnızca `%0.63–0.80`'ini (rastgele baz çizgisi $1/160 = \%0.625$) açıklar.
- **Deney 6A (U-Biçimli 62-Katman Anatomisi):**
  - **Uç katmanlar (`blk.0–2`, `blk.58–61`):** Aşırı aykırı değerli ve düşük ranklı (`blk.1`: `kurtosis = 4689.7`, `R128 cos = 1.0000`; `blk.60`: `kurt = 660.2`).
  - **Orta gövde (`blk.5–50`, ~45 katman):** Neredeyse saf maksimum-entropili Gauss tam-rank matrisler (`blk.45`: `kurt = -0.09`, `R128 cos = 0.4460`, `R512 cos = 0.6956`).
- **Shannon Sınırı:** `468.08B` dik/tam-rank parametreyi `≤ 35 GB` RAM+VRAM'e sığdırmak $R \le 0.60\text{ bpw}$ gerektirir. Maksimum entropili Gauss kaynağı için Shannon alt sınırı:
  $$D(R) \ge \sigma^2 \cdot 2^{-2R} \implies R = 0.56\text{ bpw'de } \cos \le \sqrt{1 - 2^{-1.12}} \approx 0.73$$
  Deney 5 (`0.56 bpw = 32.9 GB`) `0.65–0.72` kosinüs ile tam Shannon sınırına oturdu; `62` katman art arda zincirlendiğinde yeniden eğitim/distilasyon olmadan `0.56 bpw` anlamlı üretimi koruyamaz.

### 2. Sıfır Ek Bitli Varyans Korumalı `Hadamard + Residual VQ` Kırılması
En küçük kareler (LS) nicemlemesi her matriste normu $\cos\theta$ oranında daraltır; 3 matrisli SwiGLU bloğunda daralma $\cos^3\theta$ olarak büyür. Mevcut FP16 satır/grup ölçeğine $\hat{w}_{\text{VP}} = \hat{w}\cdot\|w\|/\|\hat{w}\|$ faktörünü katlamak (**0.00 ek bit**) SwiGLU L2 hatasını **3 kat düşürdü**:
- **`1.06 bpw` (`62.2 GB`, mevcut `169.4 GB`'dan `%63` küçük):** SwiGLU cos **`0.9781`**, L2 hata `0.6860 → 0.2341`
- **`1.56 bpw` (`91.4 GB`, `%46` küçük):** SwiGLU cos **`0.9895`**, L2 hata `0.4797 → 0.1587`
- **`2.06 bpw` (`120.7 GB`, `%29` küçük):** SwiGLU cos **`0.9952`**, L2 hata `0.2871 → 0.1031`

### 3. Gerçek Donanım Roofline & Kazanan Hibrit Mimari (`160/160` Uzman Silmeden!)
Mevcut `llama.cpp` hızının (`0.52 t/s`) sebebi Deney 6C ile kesinleşti: tek akışlı senkron NVMe okuma (`QD=1 = 2049 MB/s → 0.48 t/s`).

**En Mantıklı 3 Kademeli İlerleme Yolu (Sıfır Uzman Silme):**
1. **Kademe A — Mevcut `174.66 GB Q2_K` Üzerinde Sıfır Kalite Kayıplı Hızlandırma (`0.52 t/s → ~1.5–3.0 t/s`):**
   - `llama.cpp` / özel C++ yükleyicide **Spekülatif Öngörü (`h_L @ W_router[L+1]^T`, `24.9 μs`, `%97–99.7` isabet)** + **`QD=4` `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`** paralel NVMe ön-okuma (`2049 → 3434 MB/s`, `+68%`).
   - Güçlü kod taslak modeli (`Qwen3-4B` veya `Qwen3-1.7B` Q4_K_M, RTX 3060 VRAM'de `80+ t/s`) ile sistolik çoklu-token doğrulama.
2. **Kademe B — U-Biçimli Hibrit Sıkıştırma (`169.4 GB → ~62–88 GB`, Tüm `160/160` Uzman Tam!):**
   - Uç katmanlar (`blk.0–2`, `blk.58–61`): `H_256` Hadamard + Adaptif Düşük-Rank (`R128/R256`) → VRAM'de sabit.
   - Orta gövde (`blk.3–57`): **`VP-Hadamard + RVQ` (`1.06–1.56 bpw`)** + özel CUDA `uint8` `LUT-GEMM` çekirdeği (`16x` daha az bellek trafiği).
   - `32 GB RAM + 12 GB VRAM`, `62.2 GB` modelin **`%52`'sini** bellekte tutar → soğuk NVMe okuması `4.24 GB → ~0.75 GB/token`'a düşer → **`QD=4` Async Prefetch ile `~4.6 t/s` tek-token, güçlü taslakla `~8–15 t/s`!**
3. **Kademe C — Donanım Yükseltmesi (`64–128 GB` RAM):**
   - `62.2 GB` (`1.06 bpw VP-RHT+RVQ`) model **`64–96 GB` RAM + `12 GB` VRAM** içine **%100 sığdığında** NVMe sıfırlanır ve hız doğrudan **`15–40+ t/s`** bandına çıkar.

---

## Oluşturulan Deney Betikleri
- [exp1_svd.py](file:///C:/model_lab/exp1_svd.py) → [exp1_svd_results.json](file:///C:/model_lab/exp1_svd_results.json)
- [exp2_hadamard.py](file:///C:/model_lab/exp2_hadamard.py) → [exp2_hadamard_results.json](file:///C:/model_lab/exp2_hadamard_results.json)
- [exp3_tt_mpo.py](file:///C:/model_lab/exp3_tt_mpo.py) → [exp3_tt_mpo_results.json](file:///C:/model_lab/exp3_tt_mpo_results.json)
- [exp4_jl_router.py](file:///C:/model_lab/exp4_jl_router.py) → [exp4_jl_router_results.json](file:///C:/model_lab/exp4_jl_router_results.json)
- [exp5_rvq_lut.py](file:///C:/model_lab/exp5_rvq_lut.py) → [exp5_rvq_lut_results.json](file:///C:/model_lab/exp5_rvq_lut_results.json)
- [exp6_hardware_and_hybrid.py](file:///C:/model_lab/exp6_hardware_and_hybrid.py) → [exp6_hardware_hybrid_results.json](file:///C:/model_lab/exp6_hardware_hybrid_results.json)

---

## Deney 7 ve Canlı Üretim Motoru Evrimi (`V1 → V2 → V3 → V4 NVRTC-Fused`)

### 1. Bağımsız `67.69 GB` Viazovska-$E_8$ (`.ve8`) Paketleme (`160/160` Uzman Tam!)
- **Viazovska $E_8$ Evrensel Kafes Kod Kitabı (`240` $E_8$ kökü + `16` eksen = `256` `uint8`, `0` eğitim, `4 KB` genel tablo)** eğitilmiş k-means RVQ'yu tüm bit hızlarında geride bıraktı.
- `62 katman × 160 uzman = 9,920 uzman` (`blk.1`: `SVD-128` `6.38 MiB/uzman`; `blk.0, 2..61`: `VP-H256-E8` `6.00 MiB/uzman`, 4096-bayt hizalı) **`22.3` dakikada** bağımsız pakete dönüştürüldü:
  - `C:\model_lab\ve8_480b_1bit\qwen3_480b_e8_1bit.ve8` (`62.47 GB`)
  - `C:\model_lab\ve8_480b_1bit\qwen3_480b_e8_1bit.core.pt` (`5.22 GB`, tüm uzman-dışı ağırlıklar + Qwen3 BPE tokenizer)
  - `C:\model_lab\ve8_480b_1bit\qwen3_480b_e8_1bit.meta.json` (**Toplam: `67.69 GB`**, orijinal `174.66 GB`'dan **`-%61.2`** küçük!)

### 2. Canlı 4-Görev Benchmark Karşılaştırması (`Qwen3-Coder-480B-A35B`, Top-4, `160/160` Uzman)

| Motor / Sürüm | Disk Boyutu | Başlatma | Ort. Prefill | Ort. Decode | Tepe Decode | `llama.cpp` Hız Artışı | Kalite (4 Görev) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`llama.cpp` C++ (`Q2_K`)** | `174.66 GB` | ~`15 sn` | `2.11 t/s` | `0.52 t/s` | `0.52 t/s` | `1.00x` | 4/4 |
| **VuralAI VE8 V1 (FP32 Eager)** | **`67.69 GB`** | `6.5 sn` | `2.42 t/s` | `0.48 t/s` | `0.49 t/s` | `0.92x` | 4/4 |
| **VuralAI VE8 V2 Turbo (`INT8→BF16`)** | **`67.69 GB`** | `8.4 sn` | `2.57 t/s` | `1.23 t/s` | `1.30 t/s` | `2.37x–2.50x` | 4/4 |
| **VuralAI VE8 V3 Spec (`K=4`, `Qwen3-0.6B`)** | **`67.69 GB`** | `15.6 sn` | `3.02 t/s` | `1.14 t/s` | `1.36 t/s` | `2.19x–2.62x` | 4/4 (`%54.9` kabul, `3.07 tok/adım`) |
| **VuralAI VE8 V4 NVRTC Spec (`K=4`)** | **`67.69 GB`** | `16.9 sn` | `3.68 t/s` | `1.43 t/s` | `1.85 t/s` | `2.75x–3.56x` | 4/4 (`%51.9` kabul, `2.93 tok/adım`) |
| **VuralAI VE8 V4 NVRTC Direct (`38L` VRAM Attn)** | **`67.69 GB`** | `9.9 sn` | **`3.93 t/s`** | `1.88 t/s` | `2.23 t/s` | `3.62x–4.29x` | 3.5/4 (`4.59 t/s` tepe prefill) |
| **VuralAI VE8 V4 NVRTC Direct (`62/62L` %100 VRAM Attn)** | **`67.69 GB`** | `9.3–10.2 sn` | `2.36–2.70 t/s` | `2.46–2.60 t/s` | `2.82–3.34 t/s` | `4.73x–6.42x` | 4/4 |
| **VuralAI VE8 V5 Ultra Spec (`K=2`, `0.6B`)** | **`67.69 GB`** | `18.5 sn` | `2.79 t/s` | `2.01 t/s` | `2.13 t/s` | `3.87x–4.10x` | 4/4 (`%64.5` kabul, `2.27 tok/adım`) |
| **VuralAI VE8 V5 Ultra Spec (`K=4`, `0.6B`)** | **`67.69 GB`** | `22.5 sn` | `2.88 t/s` | `1.97 t/s` | `2.30 t/s` | `3.79x–4.42x` | 4/4 (`%55.0` kabul, `3.07 tok/adım`) |
| **VuralAI VE8 V5 Ultra Direct (`720` VRAM Exp)** | **`67.69 GB`** | `9.8 sn` | **`3.58 t/s`** | **`4.25 t/s`** | **`5.70 t/s`** | **`8.17x–10.96x`** | **4/4 Kusursuz** |
| **VuralAI VE8 V5.5 Ultra Direct (Fused Router + Decode-Pure VRAM)** | **`67.69 GB`** | **`11.1 sn`** | `3.44 t/s` | **`4.24 t/s`** | **`4.60–5.70 t/s`** | **`8.15x–10.96x`** | **4/4 (Soğuk kod `3.74→4.60 t/s`!)** |

### 3. V4 NVRTC-Fused Çekirdek ve Mimari Kırılımları
- **Harici Derleyicisiz Çalışma Zamanı CUDA (`SM_86` NVRTC):** PyTorch `2.6.0+cu124` içindeki yerleşik `nvrtc64_120_0.dll` + `nvcuda.dll` ile `~1.2 sn`'de derlenen birleşik çekirdekler ([vuralai_cuda_kernels.py](file:///C:/model_lab/vuralai_cuda_kernels.py)):
  - **`BATCH-4` Shared-Memory `E_8 LUT-GEMM` (`M=1`, 4 uzman tek çağrıda):** `0.603 ms/katman` → **tüm 62 katman `37.4 ms`** (`rel_diff = 5.95e-07`, V2 Turbo `233 ms`'den **`6.2x` hızlı!**).
  - **128-bit Vektörlü `INT8 → FP32` Attention & LM Head:** `Attn_Q`: `1.58 ms → 0.231 ms` (**`6.83x`**), `LM_Head (151,936 × 6,144)`: `19.24 ms → 2.80 ms` (**`6.86x`**, RTX 3060 `360 GB/s` bant genişliğinin **`%93`'ü**).
  - **Toplam Saf GPU Hesaplama Tavanı (480B, 1 token):** **`75.2 ms` (`13.3 t/s`)**!
- **62/62 Katman %100 VRAM Attention Keşfi:** Draft modeli kaldırıldığında `10.58 GiB` çekirdek VRAM'e **62 katmanın tamamının** `Q+K+V+O` + `LM Head` + yönlendiricileri sığdı (**Attention PCIe DMA: `172 ms → 0.0 ms`**), serbest kalan tüm WDDM Pinned RAM (`~8.5 GiB`) ise **`1,350` Pinned RAM uzmanına** ayrıldı (`140` TinyLFU VRAM + `1,350` Pinned RAM + `1,800` RAM = **`3,290` önbellekli uzman**, `%93–97.5` isabet).
- **160-Uzmanlı Seyrek MoE'de Spekülatif Çözümleme Fiziği:** `<think>\n\n</think>\n\n` hizalamasıyla `Qwen3-0.6B` kabul oranı `%13`'ten **`%54.9` ortalamaya (`Hello World` `%82.9` / `3.90 tok/adım`, `Binary Search` `%66.3` / `3.59 tok/adım`)** çıksa da, `T=5` doğrulama adım başına **`951` benzersiz uzman** (`T=1`'in **`3.83x`** katı) aktifleştirdiği için `62/62L` %100 VRAM Attention kullanan tek-token **V4 Direct** (`2.46–2.60 t/s` ort., `3.34 t/s` tepe) tüketici PCIe/NVMe donanımında daha yüksek gerçek hız verdi.

- **V5 Ultra Mimari Kırılımları (`4.25 t/s` ort., `5.70 t/s` tepe — `175 ms/token`!):**
  - **`62/62L` `H256 + Group-64 INT4` (`4.25 bpw`) Attention `Q+O`:** Tüm 62 katmanda (`blk.0` ve `blk.1` dahil) **`0.99500` kosinüs** doğruluğuyla Attention `Q+O` bellek tüketimi `8.72 GiB → 4.63 GiB`'a indi (`4.09 GiB` VRAM açıldı → **`140` → `720` TinyLFU VRAM uzmanı**, toplam **`720 VRAM + 1,350 Pinned + 1,800 RAM = 3,870` uzman!**).
  - **NVRTC `SM_86` `INT4-g64` Attention GEMV:** `Attn_Q`: `0.126 ms`, `Attn_O`: `0.127 ms` (`62L` toplam `15.7 ms`, `rel_diff = 4.2e-07`, prefill `M>8` sıfır geçici bellekli 8'li dilimlerle).
  - **Birleşik `T=1` `QK-Norm + RoPE + Static-KV + Online-Softmax GQA Flash-Decode`:** `60.5 ms` → **`2.3 ms`** (**`26.3x` hızlanma**, `rel_kv = 0.00e+00`).
  - **Sıfır-H2D Skaler Pointerlı `BATCH-4` E8 + Birleşik `VP/SwiGLU/Wsum` Çekirdekleri:** `96.9 ms` → **`30.0 ms`** (`0.483 ms/katman`, `rel_diff = 5.58e-07`, toplam saf 480B GPU hesaplaması **`54.8 ms` = `18.2 t/s` tavan!**).
  - **Zero-Copy Direct-I/O ↔ Pinned RAM Pointer Swap + Tek-Sync Router:** `6.3 MB` CPU kopyası `50 ns` pointer takasına indi (`cache_lookup`: `107.9 ms → ~5 ms`), GPU→CPU senkronizasyonu katman başına 2'den 1'e düştü (`124 → 62`).

- **Canlı OpenAI API + Web Arayüzü Doğrulaması ([ve8_live_api_test_results.json](file:///C:/model_lab/ve8_live_api_test_results.json)):**
  - `GET /health` (`12.27 sn` başlatma, `HTTP 200`), `GET /` (yerleşik karanlık Web Sohbet Arayüzü, `HTTP 200`), `GET /v1/models` (`HTTP 200`).
  - İstek 1 (Soğuk `ThreadSafeLRU`, 180 token): **`4.81 t/s` Prefill**, **`3.82 t/s` Decode** (`VRAM %35.8`, `RAM %47.1`).
  - İstek 2 (Çok-turlu bağlam, ~280+ token prompt): **`4.57 t/s` Prefill**, **`3.22 t/s` Decode**, önceki sınıf adını ve tahliye sırasını doğru korudu.

### 4. Üretim Dosyaları
- [vuralai_cuda_kernels.py](file:///C:/model_lab/vuralai_cuda_kernels.py) — Yerleşik NVRTC `SM_86` Shared-Memory `E_8 LUT-GEMM`, `INT4-g64`, `INT8` ve `GQA Flash-Decode` çekirdekleri
- [vuralai_ve8_codec.py](file:///C:/model_lab/vuralai_ve8_codec.py) — Viazovska-$E_8$ kodlayıcı/çözücü, `C_mat_tc` Tensor Core ve V5 Zero-Alloc NVRTC sarmalayıcıları
- [vuralai_e8_480b_engine.py](file:///C:/model_lab/vuralai_e8_480b_engine.py) — V5 Ultra canlı motor (OpenAI API / Sohbet / Benchmark / opsiyonel `--speculative`)
- [qwen3_draft_cuda.py](file:///C:/model_lab/qwen3_draft_cuda.py) — `<think>` hizalamalı CUDA `Qwen3-0.6B` taslak yürütücüsü
- [start_480b_ve8.bat](file:///C:/model_lab/start_480b_ve8.bat) — Tek tıkla V5 Ultra OpenAI API sunucusu (`http://127.0.0.1:8091`)
- Benchmark JSON'ları: [ve8_live_benchmark_results.json](file:///C:/model_lab/ve8_live_benchmark_results.json), [ve8_live_benchmark_v2_results.json](file:///C:/model_lab/ve8_live_benchmark_v2_results.json), [ve8_live_benchmark_v3_results.json](file:///C:/model_lab/ve8_live_benchmark_v3_results.json), [ve8_live_benchmark_v4_nvrtc_spec_k4.json](file:///C:/model_lab/ve8_live_benchmark_v4_nvrtc_spec_k4.json), [ve8_live_benchmark_v4_nvrtc_direct.json](file:///C:/model_lab/ve8_live_benchmark_v4_nvrtc_direct.json), [ve8_live_benchmark_v5_ultra_direct.json](file:///C:/model_lab/ve8_live_benchmark_v5_ultra_direct.json), [ve8_live_benchmark_v5_ultra_spec_k2.json](file:///C:/model_lab/ve8_live_benchmark_v5_ultra_spec_k2.json), [ve8_live_benchmark_v5_ultra_spec_k4.json](file:///C:/model_lab/ve8_live_benchmark_v5_ultra_spec_k4.json), [ve8_live_benchmark_v55_ultra_direct.json](file:///C:/model_lab/ve8_live_benchmark_v55_ultra_direct.json), [ve8_live_api_test_results.json](file:///C:/model_lab/ve8_live_api_test_results.json)
