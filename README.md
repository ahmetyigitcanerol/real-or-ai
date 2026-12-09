# Real or Artificial? CNN vs. Vision Transformer for AI-Generated Image Detection

BLG561E Deep Learning, Fall 2026 — Ahmet Yiğit Can Erol, Ayça Durgut, Mungunsarnai Tumurkhuu

Repo: https://github.com/ahmetyigitcanerol/real-or-ai

## Klasör yapısı
```
data/          Görseller BURADA DEĞİL (Drive'da). Sadece manifest.csv repoda.
splits/        Ortak train/val/test bölmeleri. Bir kez üretilir, herkes aynısını kullanır.
src/           Ortak kod (veri yükleme, eğitim döngüsü, değerlendirme). Notebook'lar buradan import eder.
notebooks/     Deneyler ve görselleştirmeler (çıktılar commit'te otomatik silinir).
configs/       Deney ayarları (model, lr, batch, seed...).
results/       results.csv (her deney bir satır) ve rapora girecek figürler.
```

## Kurulum (herkes bir kez)
```bash
git clone <repo-url>
cd real-or-artificial
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
nbstripout --install          # notebook çıktılarını commit'ten temizler
```
Görselleri Drive'daki ortak klasörden indirip `data/` altına koyun (`data/real/`, `data/ai/`).

## Veri kuralları
- Her görsel `data/manifest.csv`'de bir satır: `filename,label,source,generator,prompt,scene_id,collector,sha256`
  - `label`: `real` veya `ai`
  - `generator`: `camera` (gerçek fotoğraflar için), `chatgpt`, `gemini`, `midjourney`...
  - `scene_id`: Aynı sahnenin/aynı istemin tüm varyasyonları aynı id'yi alır → bölmede hep aynı tarafa düşer (veri sızıntısını önler)
  - `sha256`: Kopya tespiti için
- Kişisel bilgi içeren fotoğraflar (yüz, plaka, ev adresi) kullanılmaz; EXIF silinir.
- Ön işleme iki sınıfa da AYNI uygulanır (format, JPEG kalitesi, çözünürlük). Aksi halde model dosya formatını öğrenir.

## Git akışı
- `main` korumalı. Doğrudan push yok; sadece pull request.
- Her PR'ı başka bir grup üyesi onaylar.
- Branch'ler işe göre adlandırılır: `data-pipeline`, `resnet-baseline`, `deit-finetune`, `eval-unseen-generator`...
- Commit mesajı kısa ve ne yaptığını söylesin: `deit: freeze-backbone baseline eklendi`

## Deney kayıt kuralı
Her deney `results/results.csv`'ye bir satır ekler (model, ayarlar, seed, split, sonuçlar, commit). Başarısız denemeler de yazılır; raporda "failed experiments" bölümü bunlardan çıkacak.
