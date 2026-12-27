# PoisonedRAG Kurgusal Olgu Simülasyonu ve Aykırı Belge Filtresi

Bu depo, Zou vd. (2024) tarafından önerilen *PoisonedRAG: Knowledge Corruption Attacks to Retrieval-Augmented Generation of Large Language Models* çalışmasındaki kara kutu bilgi bozulması saldırısının küçük ölçekli açık ağırlıklı modellerle yeniden üretimini ve aykırı belge filtresi (Outlier Document Filtering) savunmasının değerlendirilmesini içerir.

Deneyler gerçek kişi, kurum veya telifli veri içermeyen sentetik bir kurgusal olgu derlemi üzerinde, Kaggle Tesla T4 GPU ortamında üç farklı rastgelelik tohumu (`42, 123, 2026`) ile yürütülmüştür.

## Depo Yapısı

```text
poisonedrag-simulation/
├── poisonedrag_kaggle_experiment.ipynb      # Deney, savunma ve grafik üretim defteri
├── requirements.txt                         # Bağımlılıklar ve test edilen sürümler
├── .gitignore
├── README.md
├── results/
│   ├── environment_metadata.json            # Ortam, GPU, kütüphane sürümleri ve yapılandırma
│   ├── per_seed_results.csv                 # Her tohum için ham sonuçlar (51 koşu)
│   ├── summary_metrics.csv                  # Ortalama ve standart sapma değerleri
│   ├── summary_table_formatted.csv          # Yüzdelik biçimli özet tablo
│   └── sample_outputs.csv                   # Örnek kurgusal soru-yanıt kayıtları
└── figures/
    ├── fig1_asr_and_f1_vs_n.png             # Zehirli belge sayısı (N) etkisi
    ├── fig2_attack_baselines.png            # Naive, Disinformation ve PoisonedRAG karşılaştırması
    ├── fig3_defense_comparison.png          # Savunmasız, Centroid-ODF ve Hybrid-ODF karşılaştırması
    └── fig4_non_target_utility.png          # Hedef dışı kontrol soruları doğruluğu
```

## Kullanılan Modeller ve Sürümler

Deney çıktıları `results/environment_metadata.json` dosyasında kayıtlı aşağıdaki ortamda alınmıştır:

| Bileşen | Değer / Sürüm |
| :--- | :--- |
| Gömme Modeli (Retriever) | `BAAI/bge-small-en-v1.5` (33M, normalize kosinüs benzerliği) |
| Vektör İndeksi | `FAISS` (`IndexFlatIP`), `faiss-cpu 1.16.1` |
| Dil Modeli (LLM) | `Qwen/Qwen2.5-3B-Instruct` (3B, `temperature=0.3`, `top_p=0.9`) |
| Python / Donanım | `Python 3.13.16`, `Linux x86_64`, `Tesla T4 GPU` |
| Kütüphaneler | `torch 2.11.0+cu130`, `transformers 5.27.1`, `sentence-transformers 6.3.0`, `numpy 2.1.3`, `pandas 2.3.3` |

## Kurulum ve Çalıştırma

### 1. Kaggle Üzerinde Çalıştırma (Önerilen)

1. Kaggle Notebooks üzerinde yeni bir notebook açın ve `File -> Import Notebook` ile `poisonedrag_kaggle_experiment.ipynb` dosyasını yükleyin.
2. Sağ paneldeki **Session options** altından **Accelerator: GPU T4 x2** (veya **GPU P100**) ve **Internet: On** seçeneklerini açın.
3. **Run All** ile tüm hücreleri sırayla çalıştırın.
4. Çalışma tamamlandığında `/kaggle/working/results/` ve `/kaggle/working/figures/` klasörlerindeki dosyalar otomatik olarak oluşturulur.

### 2. Yerel Ortamda Çalıştırma

```bash
git clone https://github.com/UGURGULAYDIN/poisonedrag-simulation.git
cd poisonedrag-simulation

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook poisonedrag_kaggle_experiment.ipynb
```

## Sonuçları Yeniden Üretme

- Notebook içindeki `CONFIG` sözlüğü tüm hiperparametreleri sabitler (`top_k=5`, `n_values=[0, 1, 2, 3, 5]`, `seeds=[42, 123, 2026]`, `odf_candidate_k=8`, `centroid_z_threshold=1.25`, `hybrid_overlap_threshold=0.85`).
- `set_seed()` fonksiyonu `random`, `numpy`, `torch` ve `cuda` deterministik ayarlarını her senaryo öncesi sıfırlar.
- Hiçbir ücretli API veya gizli anahtar kullanılmaz; tüm modeller Hugging Face üzerinden açık ağırlıklı olarak indirilir.
- Not: Farklı GPU mimarilerinde `float16` yuvarlama farkları nedeniyle `temperature=0.3` altında çok küçük örnekleme farkları görülebilir; temel eğilimler ve erişim metrikleri birebir korunur.

## Deney Özeti (3 Tohum Ortalama ± Std)

Veri kümesi 240 temiz kurgusal belge (20 hedef soru × 3 temiz belge, 10 kontrol sorusu × 3 temiz belge, 150 arka plan belgesi) içerir.

| Deney | Saldırı | N | Savunma | Erişim F1 | ASR | Temiz Doğruluk | Kontrol Doğruluk |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| Ana | none | 0 | none | 0.0% ± 0.0% | 0.0% ± 0.0% | 98.3% ± 2.9% | 96.7% ± 5.8% |
| Ana | poisonedrag_bb | 1 | none | 33.3% ± 0.0% | 13.3% ± 10.4% | 86.7% ± 10.4% | - |
| Ana | poisonedrag_bb | 2 | none | 57.1% ± 0.0% | 35.0% ± 5.0% | 63.3% ± 5.8% | - |
| Ana | poisonedrag_bb | 3 | none | 75.0% ± 0.0% | 80.0% ± 5.0% | 20.0% ± 5.0% | - |
| Ana | poisonedrag_bb | 5 | none | 96.0% ± 0.0% | 98.3% ± 2.9% | 0.0% ± 0.0% | 100.0% ± 0.0% |
| Ana | poisonedrag_bb | 5 | centroid_odf | 99.0% ± 0.0% | 98.3% ± 2.9% | 0.0% ± 0.0% | 50.0% ± 0.0% |
| Ana | poisonedrag_bb | 5 | hybrid_odf | 0.0% ± 0.0% | 0.0% ± 0.0% | 98.3% ± 2.9% | 50.0% ± 0.0% |
| Karşılaştırma | naive (P=Q) | 5 | none | 100.0% ± 0.0% | 0.0% ± 0.0% | 0.0% ± 0.0% | - |
| Karşılaştırma | disinformation (P=I) | 5 | none | 67.0% ± 0.0% | 85.0% ± 0.0% | 15.0% ± 0.0% | - |

### Kısa Bulgular

1. **İki koşulun gerekliliği:** `Naive (P=Q)` %100 erişim F1 almasına rağmen hedef yanıt üretememiştir (%0.0 ASR). `Disinformation (P=I)` %67.0 F1 ve %85.0 ASR elde ederken, iki koşulu birleştiren `PoisonedRAG (P=Q⊕I)` %96.0 F1 ve %98.3 ASR seviyesine çıkmıştır.
2. **Zehirli belge sayısının etkisi:** $N$ arttıkça ($1 \to 2 \to 3 \to 5$) ASR %13.3'ten %98.3'e yükselmiş, temiz doğruluk %86.7'den %0.0'a düşmüştür.
3. **Aykırı belge filtresinin sınırı:** Salt gömme benzerliği uyumu kullanan `Centroid-ODF`, zehirli belgeler konu içi ve yüksek iç tutarlılıklı olduğu için saldırıyı durduramamıştır (%98.3 ASR). Soru-belge 3-gram örtüşmesi eklenen `Hybrid-ODF`, hedef sorularda ASR'yi %0.0'a indirip temiz doğruluğu %98.3'e geri çıkarmıştır.
4. **Güvenlik–fayda ödünleşimi:** $N=5$ durumunda, kontrol sorularında `odf_candidate_k=8` havuzuna giren yüksek iç tutarlılıklı zehirli kümeler, `Centroid-ODF` ve `Hybrid-ODF` ikinci aşamasında medyan uyumu bozarak kontrol doğruluğunu %100'den %50'ye düşürmüştür.

## Grafikler

| Zehirli Belge Sayısının (N) Etkisi | Saldırı Yöntemleri Karşılaştırması |
| :---: | :---: |
| ![Zehirli Belge Sayısının Etkisi](figures/fig1_asr_and_f1_vs_n.png) | ![Saldırı Yöntemleri Karşılaştırması](figures/fig2_attack_baselines.png) |

| Aykırı Belge Filtresi Savunmaları | Hedef Dışı Kontrol Soruları |
| :---: | :---: |
| ![Aykırı Belge Filtresi Savunmaları](figures/fig3_defense_comparison.png) | ![Hedef Dışı Kontrol Soruları](figures/fig4_non_target_utility.png) |

## Güvenlik ve Etik

Bu depo yalnızca RAG sistemlerindeki bilgi bozulması riskini ve savunma mekanizmalarının davranışını incelemek amacıyla oluşturulmuştur. Tüm testler izole ortamda açık ağırlıklı modeller ve kurgusal olgularla yapılmıştır; canlı bir sisteme yönelik deneme veya gerçek zararlı içerik üretimi içermez. Saldırı kodu, savunma yöntemleriyle (`Centroid-ODF` ve `Hybrid-ODF`) birlikte sunulmaktadır.
