# Real or Artificial? CNN vs. Vision Transformer for AI-Generated Image Detection

BLG561E Deep Learning, Fall 2026: Ahmet Yiğit Can Erol, Ayça Durgut, Mungunsarnai Tumurkhuu

Soru: gerçek fotoğrafla yapay zekâ üretimi görseli ayırt etmede ResNet-18 (CNN) mı, DeiT-Tiny (ViT) mı daha iyi, ve eğitimde görmediği bir üreticiye hangisi daha iyi genelleşiyor?

## Veri
Görseller repoda yok (Drive'da). Repoda sadece tanım dosyaları var.

| Toplayan | Sahne | Gerçek | AI |
|---|---|---|---|
| team (`s###`) | 372 | WhatsApp / iPhone fotoğrafları | her sahnede Gemini; 200 sahnede ChatGPT ve SDXL |
| ayca (`a###`) | 483 | kamera / Instagram / diğer | her sahnede tek üretici (Gemini 202, ChatGPT 197, SDXL 84) |

AI görselleri gerçek fotoğrafı tarif eden bir metin isteminden üretildi (text-to-image). SDXL görselleri `scripts/gen_sdxl.py` ile yerelde üretildi.

Dosyalar:
- `data/pairs.csv`: sahne başına bir satır (`scene_id, group, split, collector, category, real, real_source, gemini, chatgpt, sdxl, prompt`). **`split` sütunu dondurulmuştur**; yeni veri eklense de mevcut sahnelerin split'i değişmez. Aynı yerde çekilmiş sahneler aynı `group`'ta, dolayısıyla aynı split'tedir.
- `data/manifest_s512.csv`: işlenmiş her görsel için bir satır (dosya adı, etiket, üretici, sahne, split, sha256, orijinal format/boyut bilgisi).
- `data/manifest_s512_team.csv`: aynı manifestin sadece team sahneleri (ablation için).
- `data/prompts_all.csv`, `data/rename_map.csv`, `data/ayca_near_dups.csv`: istemler, yeniden adlandırma tablosu, Ayça verisindeki yakın kopya kontrolü.

## Kurulum
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
nbstripout --install
```

## Pipeline
```bash
# 1) Ayça'nın klasörünü sahnelere ekle (yakın kopya kontrolü + split atama)
python scripts/add_collector.py --root "<PROJE_KLASORU>" --folder ayca --tag ayca --prefix a
# 2) Ön işleme (s512 protokolü): EXIF döndürme -> kısa kenar 512 -> tek JPEG q90 turu -> metadata'sız PNG
python scripts/preprocess.py --root "<PROJE_KLASORU>"
# 3) Ana deney grid'i: 2 model x 4 üretici ayarı x 3 seed, 30 epoch
powershell -ExecutionPolicy Bypass -File scripts\run_experiments.ps1
#    ablation (sadece team verisi):
python scripts/make_team_manifest.py
powershell -ExecutionPolicy Bypass -File scripts\run_experiments.ps1 -Manifest data\manifest_s512_team.csv -Name grid-team
# 4) Özet tablo (tam not eşleşmesi)
python scripts/summarize.py --notes "s512 grid-v3" --by-collector --matched
# 5) Dayanıklılık testi (JPEG, yeniden boyutlandırma, bulanıklık)
python -m src.evaluate --help
```

Eğitim: 224 rastgele kırpma, hflip / JPEG q60-95 / bulanıklık augmentasyonu (iki sınıfa da), dengeli örnekleyici, AdamW + cosine, en iyi epoch val AUC ile seçilir. Değerlendirme: 5 kırpmanın ortalama logit'i. Validation sadece eğitim üreticilerini içerir; görülmeyen üretici model seçimine girmez.

## Sonuçlar
- `results/results.csv`: her koşu bir satır (başarısız olanlar dahil).
- `results/runs/*.json`: koşu ayarları, provenance (commit, manifest hash), eğitim geçmişi ve **her test görselinin skoru** (bootstrap ve alt küme analizleri buradan yapılır).
- `results/summary_<notes>.csv`: `summarize.py` çıktısı.
- `docs/leakage_audit.md`: veri sızıntısı ve kısayol denetimi.

## Git akışı
- `main` korumalı; sadece pull request. Her PR'ı başka bir üye onaylar.
- Branch'ler işe göre: `data-pipeline`, `eval-unseen-generator`...
- Görsel ve model ağırlığı commit edilmez (`.gitignore`).
