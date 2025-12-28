# STT-RAG Entegrasyon Projesi

Bu proje, TEBARF AI Engineer Case Study kapsamında geliştirilmiş bir Speech-to-Text (STT) ve Retrieval-Augmented Generation (RAG) entegrasyonudur. Servis, sesli komutları metne çevirir ve bu metni kullanarak CEPTETEB kampanyaları hakkında bilgi verir.

## Özellikler

- **Konuşmadan Metne (STT):** Ses dosyalarını metne çevirir (`openai-whisper` kullanarak).
- **Bilgi Çıkarımı (RAG):** Metin tabanlı sorguları, kampanya veri havuzunda anlamsal olarak arar ve en alakalı sonuçları döndürür (`sentence-transformers` ve `ChromaDB` kullanarak).
- **Entegre Sorgu:** Sesli sorguları kabul eder, metne çevirir ve kampanya bilgisiyle yanıtlar.
- **RESTful API:** Tüm bu işlevleri sunan, `FastAPI` ile oluşturulmuş, dokümante edilmiş bir API.
- **Konteynerizasyon:** `Docker` ile kolayca kurulup çalıştırılabilir.
- **Test Edilmiş:** `pytest` ile yazılmış birim ve entegrasyon testleri.

## Kullanılan Teknolojiler

- **Backend:** Python, FastAPI
- **STT Modeli:** `openai-whisper`
- **RAG Teknolojileri:**
  - Embedding: `sentence-transformers`
  - Vektör Veritabanı: `ChromaDB`
- **Test:** `pytest`
- **Konteynerizasyon:** `Docker`

## Kurulum ve Çalıştırma

### Lokal Kurulum

1.  **Sanal Ortam Oluşturun:**
    ```bash
    python -m venv venv
    source venv/bin/activate  # Windows için: venv\Scripts\activate
    ```

2.  **Bağımlılıkları Yükleyin:**
    ```bash
    pip install -r requirements.txt
    ```
    *Not: `openai-whisper` kütüphanesi, sisteminizde `ffmpeg`'in yüklü olmasını gerektirir.*

3.  **Uygulamayı Başlatın:**
    `uvicorn` ASGI sunucusu ile uygulamayı başlatın. Modellerin ilk çalıştırmada indirilmesi zaman alabilir.
    ```bash
    uvicorn app.main:app --reload
    ```
    Uygulama artık `http://127.0.0.1:8000` adresinde çalışıyor olacaktır.

### Docker ile Çalıştırma

Sisteminizde Docker'ın yüklü olduğundan emin olun.

1.  **Docker İmajını Oluşturun:**
    ```bash
    docker build -t stt-rag-app .
    ```

2.  **Docker Konteynerini Çalıştırın:**
    ```bash
    docker run -p 8000:8000 --name stt-rag-container stt-rag-app
    ```
    Uygulama artık `http://localhost:8000` adresinde çalışıyor olacaktır.

## Testleri Çalıştırma

Projenin ana dizinindeyken aşağıdaki komutu çalıştırarak testleri başlatabilirsiniz:
```bash
python -m pytest -v
```

## API Endpoint'leri

### 1. Entegre STT-RAG Sorgusu

Sesli bir sorgu göndererek doğrudan kampanya sonuçlarını alır.

- **URL:** `/api/v1/stt-rag/query`
- **Metot:** `POST`
- **Body:** `form-data` -> `file`: (bir ses dosyası, örn. `soru.mp3`)

**Örnek `curl` İsteği:**
```bash
curl -X POST -F "file=@kredi_sorusu.mp3" http://127.0.0.1:8000/api/v1/stt-rag/query
```

**Örnek Yanıt:**
```json
{
  "transcribed_query": "nakit ihtiyacım için kredi var mı",
  "documents": [
    "Başlık: CEPTETEB'lilere Özel %1.99 Faizli İhtiyaç Kredisi. Açıklama: CEPTETEB Mobil'den hızlıca başvurabileceğiniz ihtiyaç kredisi ile tüm nakit ihtiyaçlarınızı anında karşılayın..."
  ],
  "metadatas": [
    {
      "id": "CEPTETEB-001",
      "title": "CEPTETEB'lilere Özel %1.99 Faizli İhtiyaç Kredisi",
      "category": "Krediler"
    }
  ]
}
```

### 2. Sadece Metin Arama (RAG)

Metin tabanlı bir sorgu ile arama yapar.

- **URL:** `/api/v1/rag/search`
- **Metot:** `POST`
- **Body:** `raw (json)`

**Örnek `curl` İsteği:**
```bash
curl -X POST -H "Content-Type: application/json" \
-d '{"query": "yatırım seçenekleri"}' \
http://127.0.0.1:8000/api/v1/rag/search
```

### 3. Sadece Ses Transkripsiyonu (STT)

Bir ses dosyasını metne çevirir.

- **URL:** `/api/v1/stt/transcribe`
- **Metot:** `POST`
- **Body:** `form-data` -> `file`: (bir ses dosyası)

**Örnek `curl` İsteği:**
```bash
curl -X POST -F "file=@test.mp3" http://127.0.0.1:8000/api/v1/stt/transcribe
```
