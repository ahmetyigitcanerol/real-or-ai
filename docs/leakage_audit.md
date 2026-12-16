# Veri sızıntısı denetimi (14 Aralık 2026)

Üç bağımsız denetim yapıldı: (A) split/tekrar/kod, (B) format ve sinyal izleri, (C) içerik ve geometri.
Hiçbiri model eğitmedi; bulgular dosyalar ve basit sınıflandırıcılarla ölçüldü. Kritik iddialar ayrıca yeniden ölçüldü.

## Özet tablo

| # | Bulgu | Durum | Önem |
|---|---|---|---|
| 1 | Her sahne tek split'te; manifest.csv ve manifest_j90.csv aynı split'i veriyor; sha256 tekrar yok | ölçüldü | TEMİZ |
| 2 | Test verisi eğitime/model seçimine hiçbir yoldan girmiyor; LOGO doğru kurulmuş; augmentasyon sadece eğitimde | kod incelendi | TEMİZ |
| 3 | s001–s010 UUID eşleşmesi doğru; 15 rastgele sahnede 4 kaynak aynı konuyu gösteriyor | göz kontrolü | TEMİZ |
| 4 | EXIF, ICC, C2PA, PNG metin blokları işlenmiş dosyalara geçmiyor | 1143 dosya tarandı | TEMİZ |
| 5 | SDXL görünmez filigranı yok; Gemini/ChatGPT köşelerinde logo yok | ölçüldü | TEMİZ |
| 6 | Kategori dengesi split'ler ve üretici alt kümeleri arasında dengeli (χ² p=0.74–0.86); prompt'larda "4k, bokeh, photorealistic" gibi yönlendirme yok | ölçüldü | TEMİZ |
| 7 | **Ham veride son codec izi sızıyor:** Gemini WEBP blok ızgarası, ChatGPT/SDXL'de 4:4:4 renk çözünürlüğü (gerçek ve Gemini 4:2:0). Basit özelliklerle gerçek vs her üretici AUC 0.99–1.00 | ölçüldü | **KRİTİK (ham veri sonuçları için)** |
| 8 | **Yeniden boyutlandırma asimetrisi:** Gemini'nin %95'i hiç yeniden örneklenmiyor (ölçek 1.00); SDXL 0.84, ChatGPT 0.70, WhatsApp gerçekleri 0.49, iPhone 0.25. Ölçek, gerçeklerde gürültü/spektrumu ölçülebilir şekilde değiştiriyor (ρ≈0.2–0.3) ve j90 bunu silmiyor | ölçüldü | **BÜYÜK** |
| 9 | j90 veride bile basit gürültü/spektrum özellikleri AUC 0.83–0.94 veriyor; real-vs-Gemini ile eğitilen basit model, DeiT ile neredeyse aynı transfer desenini veriyor (Gemini 0.92–0.98, ChatGPT 0.57–0.72, SDXL 0.47–0.63) | ölçüldü; DeiT'in aynı şeyi kullandığı kanıtlanmadı | **BÜYÜK (şüphe)** |
| 10 | Stil farkı: ton/keskinlik özellikleri AUC 0.70–0.90; SDXL'de hiç kırpılmış (255) piksel yok → tek başına AUC ~0.9. Keskinlik yönü üreticiye göre ters (Gemini/ChatGPT daha keskin, SDXL daha yumuşak) | ölçüldü | BÜYÜK (transferi açıklıyor) |
| 11 | Test seti küçük: ChatGPT/SDXL için AUC standart hatası ≈0.06 (ör. 0.525 → %95 GA 0.40–0.65). Ham vs j90 ve ChatGPT vs SDXL farkları gürültü içinde; sadece "görülen üretici ≫ görülmeyen" farkı sağlam | simülasyon | BÜYÜK (yorum için) |
| 12 | Aynı yerde çekilmiş farklı sahneler: ~3 test sahnesinin train'de "kardeşi" var (s334/s317, s225/s223, s238/s248) | göz kontrolü | KÜÇÜK |
| 13 | 28 iPhone fotoğrafının hepsi s001–s030'da (22 train / 4 val / 2 test); Display P3 renk profili yok sayılıyor | ölçüldü | KÜÇÜK |
| 14 | En-boy oranı kaynağa göre farklı (Gemini 9:16, gerçek 3:4) → model sadece 224 parça gördüğü için doğrudan kullanamaz; görüntü bazlı baseline'larda kullanılır | ölçüldü | KÜÇÜK (CNN için) |
| 15 | Erken durdurma ve raporlanan val_acc aynı 112 görsel üzerinden | kod | KÜÇÜK |

## Ne anlama geliyor
- Train/test arasında klasik sızıntı (aynı görsel, aynı sahne, test verisiyle model seçimi) **yok**.
- Asıl sorun **kısayol (confound)**: sınıflar ve üreticiler, "yapay zekâ olma"dan bağımsız düşük seviyeli izlerle ayrılabiliyor (son codec, yeniden örnekleme ölçeği, pozlama/kırpılma). Görülen üreticideki yüksek skorların (0.96–0.98) bir kısmı bu izlerden geliyor olabilir; görülmeyen üreticilerdeki çöküş de bununla tutarlı.

## Düzeltmeler (öncelik sırasıyla)
1. Ana veri olarak ham veriyi bırak; en az j90 kullan.
2. Ölçeği eşitle: tüm kaynakları yeniden örneklenmiş hale getir — `--short 512 --recompress 90` (Gemini dahil herkes küçültülür, "hiç küçültülmemiş" izi kalkar). Eğitimde rastgele ölçek augmentasyonu eklenebilir.
3. Teşhis deneyi: Gemini ile eğitilmiş modeli `src/evaluate.py` ile `resize0.75` / `resize0.5` altında test et. Gemini AUC'si belirgin düşerse model ölçek izine yaslanıyor demektir.
4. Her ayarı 3 seed ile koş; AUC'leri sahne bazlı bootstrap güven aralığıyla raporla (train.py artık görsel bazlı skorları kaydediyor).
5. Raporda bu tabloyu "sınırlılıklar / veri sızıntısı analizi" bölümü olarak kullan.

Ayrıntılı raporlar ve script'ler: denetim çalışma klasörü (A/B/C REPORT.md).

# Ek denetim (15 Aralık 2026, 855 sahne, s512)

| # | Bulgu | Durum | Önem |
|---|---|---|---|
| 16 | pairs.csv ↔ manifest_s512.csv birebir (855 sahne, 2109 görsel); sahne/grup/sha256/orijinal dosya düzeyinde split'ler arası tekrar yok | ölçüldü | TEMİZ |
| 17 | Validation sadece eğitim üreticilerini içeriyor; 50 koşunun AUC/recall değerleri kayıtlı tahminlerden yeniden hesaplandı, hepsi tuttu | kod + yeniden hesap | TEMİZ |
| 18 | Ayça'nın 483 gerçek–AI çifti tek tek gözle kontrol edildi: numara kayması ve yanlış eşleşme yok; 16 SDXL çifti "zayıf eşleşme" (konu aynı, ana öğe farklı); hiçbiri gerçek fotoğrafın düzenlenmiş kopyası değil | göz kontrolü | TEMİZ |
| 19 | 6 Gemini görseli (a001, a109, a160, a172, a295, a487) fotoğraftaki çok özgül ayrıntıları taşıyor; Ayça'nın Gemini çıktılarının en-boy oranı fotoğrafınkiyle %85 tutuyor (team Gemini %12, şans %36). Ayça'nın beyanı (15 Ara): fotoğraflar üreticilere verilmedi; Claude her fotoğrafa bakıp prompt yazdı, üreticilere sadece prompt verildi. Oran ve ayrıntılar büyük ihtimalle prompt metninden geliyor; prompt dosyasıyla doğrulanacak. Team ve Ayça prompt'larının yazım talimatı farklı (ayrıntı düzeyi, oran) | beyan + ölçüm | KÜÇÜK (prompt protokolü farkı) |
| 20 | Test setlerinde tüm test gerçekleri kullanılıyor (ör. SDXL testinde 128 gerçek : 42 AI). Sadece eşli gerçeklerle AUC en fazla ~0.05 değişiyor; summarize.py `--matched` ile ikisi de raporlanıyor | ölçüldü | KÜÇÜK |
| 21 | Toplayıcı karışıklığı: team ve ayca sahnelerinin üretici dağılımı farklı; toplayıcı kimliği tek başına "AI" etiketini zayıf tahmin ediyor (AUC ~0.6). Toplayıcı bazında AUC (`--by-collector`) bu yüzden raporlanıyor | ölçüldü | KÜÇÜK |
| 22 | Ayça SDXL test/val setleri çok küçük (10 / 9 AI görsel); `sdxl@ayca` yorumlanmamalı | sayıldı | KÜÇÜK |
| 23 | Kayıt hataları düzeltildi: summary.csv üzerine yazılıyordu, `--notes` kısmi eşleşme yapıp farklı deneyleri karıştırabiliyordu, run JSON'ları .gitignore'a takılıyordu, koşular commit/manifest bilgisini saklamıyordu | kod | DÜZELTİLDİ |
| 24 | **Ölçek müdahalesi** (`scripts/intervention_scale.py`): 88 orta çözünürlüklü gerçek test fotoğrafı, AI görsellerinin küçültme faktörüyle (Gemini-team 0.677, SDXL 0.571, ChatGPT 0.471) orijinalden yeniden işlendi; aynı merkez kırpma mevcut faktörle kontrol olarak kullanıldı (koşul A, s512 ile 128/128 birebir). Etkinin yönü eğitim üreticisine bağlı: ChatGPT'nin eğitimde olduğu 4 ayarda gerçekler daha gerçek göründü, görülmeyen üretici AUC'si +0.035 ile +0.055 arttı (%95 GA alt sınırları +0.006 ile +0.018; 3 seed'de aynı yön). Gemini ile eğitilen ResNet'te AUC 0.007–0.020 düştü (3 seed'de aynı yön, GA sıfırı içeriyor). DeiT'in Gemini ile eğitilen ayarlarında değişim −0.002 ile +0.016 (GA sıfırı içeriyor). Keskinlik ve nesne boyutu ayrılamadı; GA sadece görsel örneklemesini yansıtıyor; çok büyük/küçük orijinaller ve Ayça Gemini'si kapsam dışı | müdahale deneyi + bootstrap (1000) | ORTA (modeller ölçeğe iki yönde duyarlı) |
| 25 | **Tüm gerçeklerde aynı yer taraması** (`audit_checks.py neardup`, DeiT + ORB/RANSAC): 11 bağlantı. Ayça–Ayça 3 (zaten aynı grupta), team–team 8. Bunların 4'ü split'ler arası: s245(val)–s254(test), s249(train)–s257(val), s272(val)–s273(train), s312(train)–s326(val); hepsi gözle doğrulandı. Gözle bulunan 3 test–train çiftini (s334/s317, s225/s223, s238/s248) tarama yakalamadı. Team–Ayça arasında bağlantı yok. Dondurulmuş split değiştirilmedi; 4 test sahnesi (s254, s334, s225, s238) testten çıkarıldığında grid-v3 AUC'leri en fazla 0.005 değişiyor. 11 çift `data/same_place_pairs.csv`'ye yazıldı, k-fold'da aynı fold'a konuyor | tarama + göz + duyarlılık | KÜÇÜK |
| 26 | **Split değişkenliği (k-fold)**: dondurulmuş test dışındaki 727 sahnede 5 sahne-gruplu fold (aynı yer çiftleri aynı fold'da, iç validation ayrı fold'dan), Gemini ile eğitim, her fold tek seed. Fold'lar arası std görülmeyen üreticide seed std'sine yakın (DeiT ChatGPT 0.019'a karşı 0.015, ResNet SDXL 0.069'a karşı 0.072); görülen Gemini'de DeiT için yaklaşık beş katı (0.021'e karşı 0.004). DeiT, görülmeyen üreticide 10 fold karşılaştırmasının 10'unda ResNet'ten yüksek: ChatGPT +0.068 ± 0.035, SDXL +0.081 ± 0.051 (dondurulmuş testte +0.12/+0.13; dondurulmuş split ResNet için ortalamadan zor). Fold std'si split ile eğitim gürültüsünü ayırmıyor; hiperparametreler fold'larda yeniden seçilmedi | k-fold (10 koşu) | ORTA (belirsizlik raporlaması) |
| 27 | **Düşük seviyeli öznitelikler** (`audit_checks.py pixels`, 11 öznitelik): basit sınıflandırıcı gerçeği Gemini'den 0.813, ChatGPT'den 0.854, SDXL'den 0.971 AUC ile ayırıyor. Gemini ve ChatGPT'de en önemli öznitelik küçültme oranı (oran hariç 0.74–0.77); team Gemini'deki 0.985'in neredeyse tamamı ölçekten. SDXL'de sinyal üretici stili (düşük gürültü, kırpılmış piksel yok). HEIF ve JPEG kaynaklı gerçekler arasında çift sıkıştırma izi yok (AUC 0.49–0.52). SDXL'in yüksek kaymış-ızgara değeri üreticinin izi olabilir (hipotez). Model skorları sınıf içinde bu özniteliklerle orta düzeyde ilişkili (\|ρ\| ≤ 0.44): Gemini ile eğitilen modellerde gerçeklerin skoru küçültme oranıyla, ChatGPT ile eğitilenlerde doygunlukla artıyor | öznitelik + gruplu CV + korelasyon | ORTA |
| 28 | **Karar eşiği**: eşik validation'da balanced accuracy'ye göre seçildi (testte seçilmedi). Eşikler 0.19–0.58, aynı ayarda seed'den seed'e değişiyor. Görülen üreticide 0.5 uygun, validation eşiği bir şey değiştirmiyor. Görülmeyen üreticide balanced accuracy DeiT'te +0.04 ile +0.06, ResNet'te en fazla +0.06 arttı; AI recall yine 0.35–0.64. Görülmeyen üreticinin skorları "gerçek" tarafına kaymış; görülen üreticilerden oluşan validation bunu düzeltemez. Ana metrik AUC | checkpoint + val tahminleri | ORTA |
