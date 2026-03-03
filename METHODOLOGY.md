# HEP-CoPilot: Methodology and System Design

> **Proje özeti:** HEP-CoPilot, CMS/ATLAS yayınlarından bilimsel muhakeme üretebilen, çok-ajanlı (multi-agent) bir yapay zeka sistemidir. Klasik bilgi çıkarımının (information retrieval) ötesine geçerek metin, tablo, figür ve denklemleri birlikte analiz eder; argüman üretir, karşılaştırma yapar ve yeni fiziksel içgörü sağlar.

---

## İçindekiler

1. [Genel Mimari](#1-genel-mimari)
2. [Adım 1 – Veri Toplama ve Hazırlama](#2-adım-1--veri-toplama-ve-hazırlama)
3. [Adım 2 – Veri Depolama ve İndeksleme](#3-adım-2--veri-depolama-ve-i̇ndeksleme)
4. [Adım 3 – Mission Control: Intent Classification](#4-adım-3--mission-control-intent-classification)
5. [Adım 4 – Router: Agent Seçimi](#5-adım-4--router-agent-seçimi)
6. [Adım 5 – Orchestrator ve Uzman Agentlar](#6-adım-5--orchestrator-ve-uzman-agentlar)
7. [Adım 6 – Reasoning Agent](#7-adım-6--reasoning-agent)
8. [Adım 7 – Plotter Agent](#8-adım-7--plotter-agent)
9. [Adım 8 – Synthesis Agent](#9-adım-8--synthesis-agent)
10. [Adım 9 – Control Agent](#10-adım-9--control-agent)
11. [Retrieval Stratejisi](#11-retrieval-stratejisi)
12. [İzlenebilirlik ve Loglama](#12-i̇zlenebilirlik-ve-loglama)
13. [Teknoloji Yığını](#13-teknoloji-yığını)

---

## 1. Genel Mimari

Sistem, LangGraph tabanlı bir state machine üzerine inşa edilmiştir. Her soru bir **durum (state)** olarak sisteme girer ve node'lardan geçerek zenginleştirilir. Pipeline sekizli adım boyunca sıralı işlenir.

```
     +------------------+          +-----------------------------+
     |   Kullanıcı       |          |   PostgreSQL + pgvector     |
     |   (Streamlit UI)  |          |   (Vector DB)               |
     +--------+----------+          +------+----------+-----------+
              |                            |          |
              | soru                       | embed.   | retrieval
              v                            v          v
     +------------------+
     |  Mission Control |   ← Intent Classification, Physics Semantics
     +--------+---------+
              |
              v
     +------------------+
     |     Router       |   ← Agent Seçimi, Yönlendirme
     +--------+---------+
              |
              v
+----------------------------------------------------+
|             Orchestrator Agent                     |
|  +----------+  +----------+  +----------+         |
|  | Text     |  | Table    |  | Figure   |         |
|  | Agent    |  | Agent    |  | Agent    |         |
|  +----------+  +----------+  +----------+         |
|  +----------+  +----------------------+           |
|  | Equation |  | Terminologist        |           |
|  | Agent    |  | Agent                |           |
|  +----------+  +----------------------+           |
+--------------------+-------------------------------+
                     |
                     v
            +------------------+
            |  Reasoning Agent |   ← Bilimsel Muhakeme, Argüman Üretimi
            +--------+---------+
                     |
                     v
            +------------------+
            |  Plotter Agent   |   ← Görsel Üretimi (Plotly)
            +--------+---------+
                     |
                     v
            +------------------+
            |  Synthesis Agent |   ← Multi-Kaynak Sentezi
            +--------+---------+
                     |
                     v
            +------------------+
            |  Control Agent   |   ← Kalite Kontrolü, Hard Stop
            +--------+---------+
                     |
                     v
            +------------------+
            |   FINAL OUTPUT   |
            +------------------+
```

---

## 2. Adım 1 – Veri Toplama ve Hazırlama

### 2.1 Makalelerin Seçimi

Bu projeye üç CMS makalesi dahil edilmiştir:

| Paper | arXiv ID | Konu |
|-------|----------|------|
| Paper 1 | 2410.09164v2 | HSCP (Heavy Stable Charged Particles) |
| Paper 2 | 2409.10806v2 | LLP (Long-Lived Particles), H → SS |
| Paper 3 | 2506.08825v2 | RPV/SYY stop pair production |

### 2.2 Kaynak Formatları

Her makale için iki tür veri kaynağı kullanılmıştır:

1. **arXiv TeX kaynak dosyaları (`.tex`):** Tam makale metni, denklemler, tablo ortamları ve figür başlıkları.
2. **HEPData CSV paketleri:** Her figür/tablo için sayısal nokta verileri (`Table1.csv`, `Figure6left.csv`, vb.).

### 2.3 LaTeX Parsing (TeX → Yapılandırılmış Veri)

`data_processing/latex_parser.py` modülü ile TeX dosyaları aşağıdaki yapılara ayrıştırılır:

```
TeX Dosyası
    │
    ├── sections[]          → paragraf metinleri, başlıklar
    ├── tables[]            → tablo ortamları (caption + LaTeX kodu)
    │       └── table_rows[]  → her satır ayrıştırılır (metric, value, unit)
    ├── figures[]           → figür başlıkları ve referanslar
    └── equations[]         → matematiksel ifadeler ve bağlamları
```

**Uygulanan adımlar:**
- `\section{}`, `\subsection{}` blokları section olarak bölümlenir
- `tabular`, `table` ortamları regex ile çıkarılır; satırlar `&` ile ayrıştırılır
- `\begin{figure}`, `\caption{}` blokları figür metadatası oluşturur
- `\begin{equation}`, `align` ortamları denklem bağlamıyla birlikte kaydedilir
- `pylatexenc` ile LaTeX → unicode dönüşümü yapılır

### 2.4 HEPData CSV Ingestion

`data_sources/hepdata_csv_ingest.py` modülü ile:

```
HEPData CSV Klasörü
    │
    ├── Table1.csv   → hep_tables + table_rows (metadata + satırlar)
    ├── Figure6left.csv → hep_figures + hep_bins (bin başlangıç, bitiş, değer)
    └── ...
```

- Her CSV dosyası bir `hep_figure` kaydı oluşturur
- Sayısal sütunlar `hep_bins` tablosuna x_low, x_high, y_value, uncertainty olarak yazılır
- Bu adım **offline** (ingestion zamanı) yapılır; sorgu zamanında dosya parse edilmez

---

## 3. Adım 2 – Veri Depolama ve İndeksleme

### 3.1 Veritabanı Şeması

**PostgreSQL + pgvector** kullanılmaktadır. Temel tablolar:

| Tablo | İçerik |
|-------|--------|
| `papers` | Makale ID, arXiv ID, başlık |
| `sections` | Bölüm adı, metin içeriği, embedding vektörü |
| `hep_figures` | Figür ID, başlık, kaynak dosya, paper_id |
| `hep_bins` | Figür ID, x_low, x_high, y_value, uncertainty |
| `hep_tables` | Tablo adı, başlık, LaTeX kodu |
| `table_rows` | Tablo satırları (metric, value, unit) |
| `equations` | LaTeX ifadesi, bağlam metni |

### 3.2 Embedding ve Vektör İndeksleme

- `embeddings.py` ile `sections`, `hep_figures` ve `hep_tables` için vektör temsiller üretilir
- Embedding modeli: `nomic-embed-text` (Ollama aracılığıyla yerel)
- Vektörler `pgvector` uzantısıyla PostgreSQL'e yazılır
- Sorgulama: cosine benzerliği (`<=>` operatörü)

### 3.3 Paper Registry

`data/papers_manifest.yaml` dosyası canonical paper tanımlarını tutar. Bu sayede:
- `"article1"`, `"Article 1"`, `"arXiv:2410.09164"` gibi tüm takma adlar tek bir `paper_key`'e çözülür
- Her sorgu doğru `paper_id` kapsamında izole edilir
- Veri karışımı (article confusion bug) önlenir

---

## 4. Adım 3 – Mission Control: Intent Classification

**Dosya:** `graph/mission_control.py`

Mission Control, pipeline'ın ilk node'udur. Amaçları:
1. Kullanıcının sorusunu anlamlandırma (intent classification)
2. Fizik semantiği çıkarma (hangi observable, hangi model, limits mi, comparison mı)
3. Hangi agent'ların kullanılması gerektiğini önermek

### Çalışma Adımları

```
Kullanıcı Sorusu
       │
       ▼
  Fizik Intent Analizi
  (parse_physics_intent)
       │
       ├── observable tipi    (xsec_limit, counting, comparison, term_definition, ...)
       ├── requires_figure?   (True/False)
       ├── requires_table?    (True/False)
       ├── explicit references ("Figure 6", "Table 5", ...)
       └── is_graph_question? (True/False)
       │
       ▼
  LLM ile Intent Sınıflandırma
  (Ollama llama3.2 → JSON çıktı)
       │
       ├── intent_type       (figure_interpretation, table_query, terminology_explanation, ...)
       ├── suggested_agents  (["figure_agent", "reasoning_agent"], ...)
       └── confidence        (0.0 – 1.0)
       │
       ▼
  Evidence Enforcement (hard rules)
  ┌─────────────────────────────────────────────────────────┐
  │ RULE 1: is_graph_question → figure_agent eklenmesi zorundur   │
  │ RULE 2: explicit_table_ref → table_agent eklenmesi zorundur   │
  │ RULE 3: evidence.text → text_agent eklenmesi önerilir         │
  └─────────────────────────────────────────────────────────┘
       │
       ▼
  State'e yazılır: intent, suggested_agents, physics_intent
```

---

## 5. Adım 4 – Router: Agent Seçimi

**Dosya:** `graph/router.py`

Router, Mission Control'ün çıkardığı intent'e göre hangi agent'ların çalışacağına karar verir.

### Yönlendirme Mantığı

```
confidence ≥ 0.8  →  suggested_agents kullan (max 3)
confidence ≥ 0.5  →  intent_type -> routing_map'e bak + suggested ile birleştir
confidence < 0.5  →  güvenli fallback: [text_agent, terminologist_agent]
```

### Intent → Agent Haritası

| Intent Tipi | Seçilen Agentlar |
|-------------|-----------------|
| `figure_interpretation` | figure_agent, text_agent |
| `table_query` | table_agent, text_agent |
| `terminology_explanation` | terminologist_agent, text_agent |
| `equation_analysis` | equation_agent, text_agent |
| `comparison` | table_agent, figure_agent, reasoning_agent |
| `cross_reference` | text_agent, reasoning_agent |
| `general_qa` | text_agent, terminologist_agent |

### Cross-Paper / Reasoning Tetikleyiciler

Sorgu şu kelimeleri içeriyorsa `reasoning_agent` otomatik eklenir:
`compare, comparison, consistent, gaps, cross-paper, parameter space, unexplored, future`

---

## 6. Adım 5 – Orchestrator ve Uzman Agentlar

**Dosya:** `graph/orchestrator.py`, `graph/agent_nodes.py`

Orchestrator, seçilen agent'ları **sıralı** olarak çalıştırır (`multi_agent_runner` node). Her agent çıktısını state'e yazar; sonraki agent bu state'i okuyabilir.

### Agent Mimarisi

Her uzman agent şu şablonu izler:

```
Soru + paper_id
     │
     ▼
DB Retrieval (vektör veya keyword)
     │
     ▼
Re-rank / Deterministik Seçim
     │
     ▼
LLM Prompt (soru + kanıt)
     │
     ▼
Cevap + Kaynak Referansları
```

---

### 6.1 Text Agent

**Görev:** Makale metninden ilgili pasajları bulur, genel metin tabanlı soruları yanıtlar.

```
Soru
 │
 ▼
sections tablosunda vektör arama
 │
 ▼
Top-k pasaj seçimi
 │
 ▼
LLM: "Bu pasajlara dayanarak soruyu cevapla"
 │
 ▼
Metin cevabı + kaynak section referansı
```

---

### 6.2 Terminologist Agent

**Görev:** DPS, MPI, UE, HSCP, RPV gibi fizik terimlerini bağlamıyla açıklar.

```
Terim / Soru
 │
 ▼
term_cache'de ara (DB)
 │
 ├── Bulunduysa → cache'den döndür
 └── Bulunmadıysa
         │
         ▼
     sections'dan bağlamsal pasaj çek
         │
         ▼
     LLM Prompt:
     "Bu terimi bu analiz/makale bağlamında açıkla.
      Tanım + nerede önemli + analizle bağlantı ver."
         │
         ▼
     Tanım + Bağlam + Örnek → cache'e yaz
```

---

### 6.3 Table Agent

**Görev:** Tablo içeriğinden sayısal sonuçları bulur ve yorumlar.

```
Soru
 │
 ▼
hep_tables / table_rows tablosunda arama
(vektör veya ILIKE fallback)
 │
 ▼
Aday tablolar + satırlar
 │
 ▼
LLM Prompt:
"Bu tablo satırlarından soruya en iyi cevap nedir?
 Metric, değer ve birimleri belirt."
 │
 ▼
Cevap + tablo referansı (hangi tablo, hangi satır)
[Debug modunda: SQL preview de gösterilir]
```

---

### 6.4 Figure Agent

**Görev:** Figür bulur; `hep_bins` varsa Plotly ile deterministik grafik üretir. Opsiyonel olarak llava (vision LLM) ile görsel analiz yapar.

```
Soru
 │
 ▼
hep_figures'da vektör + lexical arama
 │
 ▼
Re-rank + Heuristics
 │
 ├── Soru "Figure 6" gibi açık ref içeriyorsa
 │    → doğrudan o figürü seç (top_k'a girmese bile)
 └── Değilse → skor sıralaması
 │
 ▼
hep_bins mevcut mı?
 │
 ├── Evet → Plotly ile histogram çiz
 │          → Sayısal değerleri çıkar (extracted_values)
 └── Hayır → Figür başlığı + metin bağlamı ile LLM cevabı
 │
 ▼
Opsiyonel: PDF → PNG (PyMuPDF) + llava görsel analiz
 │
 ▼
Cevap + figür referansı + (varsa) plot
```

---

### 6.5 Equation Agent

**Görev:** Makaledeki matematiksel denklemleri bağlamıyla birlikte açıklar.

```
Soru (denklem referansı veya matematiksel terim)
 │
 ▼
equations tablosunda arama
 │
 ▼
Denklem + bağlam metni
 │
 ▼
LLM Prompt:
"Bu denklemi fiziksel bağlamda açıkla.
 Parametrelerin anlamı nedir?"
 │
 ▼
Denklem açıklaması + fiziksel yorum
```

---

## 7. Adım 6 – Reasoning Agent

**Dosya:** `agents/reasoning_agent.py`

Reasoning Agent, diğer agent'ların ürettiği ham bulguları **bilimsel argümana** dönüştürür.

### Digits → Arguments → Reasoning Akışı

```
Ham Bulgular (Agent Çıktıları)
[sayılar, tablo satırları, figür değerleri]
         │
         ▼
    DIGITS aşaması
    "Hangi sayılar var, kaynak nedir?"
         │
         ▼
    ARGUMENTS aşaması
    "Bu sayılar hangi varsayımlar altında,
     hangi metodoloji ile elde edildi?"
         │
         ▼
    REASONING aşaması
    ┌──────────────────────────────────────────┐
    │ • Deneyler arası karşılaştırma           │
    │ • Parametre duyarlılığı analizi          │
    │ • Dışlanmamış parametre uzayları         │
    │ • Tutarsızlık / ayrışma tespiti          │
    │ • Coverage gap analizi                   │
    └──────────────────────────────────────────┘
         │
         ▼
    Gerekçeli Bilimsel Cevap
    (argüman + kaynak + confidence)
```

### Cross-Paper Reasoning

Birden fazla makale söz konusu olduğunda:
- Her makalenin kanıtları ayrı ayrı toplanır
- Ortak fiziksel bağlamda değerlendirilir
- Tutarlılık / ayrışma analiz edilir
- Açık kalan (henüz dışlanmamış) parametre uzayları belirlenir

---

## 8. Adım 7 – Plotter Agent

**Dosya:** `agents/plotter_agent.py`, `graph/agent_nodes.py`

Plotter Agent, Reasoning Agent'ın çıkardığı sayısal verileri kullanarak **fiziksel olarak anlamlı, interaktif grafikler** üretir.

```
Sayısal Veri
(hep_bins / extracted_values)
         │
         ▼
    Veri Doğrulama
    (extrapolation fraction kontrolü,
     monotonicity, unit consistency)
         │
         ▼
    Trace Oluşturma (Plotly)
    ┌──────────────────────────────────┐
    │ • Birden fazla model/kanal       │
    │ • Hata bantları (uncertainty)    │
    │ • Log/linear eksen otomatik      │
    │ • CMS stil renk paleti           │
    └──────────────────────────────────┘
         │
         ▼
    HTML Çıktı (interaktif Plotly figürü)
         │
         ▼
    Streamlit'e gönderilir
```

**Özellikler:**
- Tek bir canvas'ta birden fazla paper/kanal birleştirilebilir
- Theory cross-section eğrisi ile overlap karşılaştırması
- Exclusion noktaları otomatik işaretlenir

---

## 9. Adım 8 – Synthesis Agent

**Dosya:** `graph/synthesis_control.py`

Synthesis Agent, tüm agent çıktılarını **tek, tutarlı bir yanıt** haline getirir.

```
Agent Yanıtları
[text_response, table_response,
 figure_response, reasoning_response,
 plot_path, equation_response, ...]
         │
         ▼
    Önem Sıralaması
    (her agent'ın confidence değeri)
         │
         ▼
    Birleştirme Stratejisi
    ┌─────────────────────────────────────────────┐
    │ 1. En yüksek confidence → ana cevap         │
    │ 2. Destekleyici kanıtlar eklenir            │
    │ 3. Kaynak referansları listelenir           │
    │ 4. Plot varsa nihai cevaba dahil edilir     │
    └─────────────────────────────────────────────┘
         │
         ▼
    LLM ile Final Yazım
    (soru + tüm kanıtlar → tek tutarlı metin)
         │
         ▼
    Sentezlenmiş Yanıt
    + agents_used listesi
    + confidence skoru
    + kaynak referansları
```

---

## 10. Adım 9 – Control Agent

**Dosya:** `graph/synthesis_control.py`

Control Agent, üretilen yanıtı kalite kriterleri açısından kontrol eder. Başarısız kontrolde sistemi yeniden dener veya güvenli bir fallback döndürür.

```
Sentezlenmiş Yanıt
         │
         ▼
    Kalite Kontrolleri
    ┌─────────────────────────────────────────────┐
    │ • Yanıt uzunluğu yeterli mi? (min tokens)   │
    │ • Kaynak var mı? (boş kaynak = red)         │
    │ • Confidence eşiği geçildi mi?              │
    │ • Hard stop koşulu oluştu mu?               │
    │   (observable mismatch, paper_id karışımı)  │
    └─────────────────────────────────────────────┘
         │
         ├── PASS → Final Output'a geç
         │
         └── FAIL
               │
               ├── retry_count < MAX → Synthesis'e geri dön
               └── retry_count = MAX → Safe fallback yanıt döndür
```

**Hard Stop Koşulları:**
- Figure agent bir figür bulamadıysa ve soru açıkça figür gerektiriyorsa
- Yanlış paper_id'den veri çekildiği tespit edilirse
- Observable guard bir sorunun başka bir makaleye ait veriye yönlenmesini engellerse

---

## 11. Retrieval Stratejisi

Sistem, iki modda çalışabilir:

### Mod 1: Embedding Açık (Vektör Arama)

```
Soru → nomic-embed-text → sorgu vektörü
     → pgvector cosine search (<=>) 
     → Top-k sonuç
     → Lexical re-rank (opsiyonel)
```

### Mod 2: Embedding Kapalı (BM25 / Keyword Fallback)

```
Soru → anahtar kelimeler çıkar
     → PostgreSQL ILIKE sorgusu
     → Sonuçları döndür
```

### Deterministik Seçim (Figure Agent)

Soru "Table N" veya "Figure N" gibi açık referans içerdiğinde:
- Top-k sıralamaya girmeden bile doğrudan hedef seçilir
- Bu, "ben Figure 6'yı soruyorum ama sistem Figure 1'e gidiyor" hatasını önler

---

## 12. İzlenebilirlik ve Loglama

Tüm karar adımları loglanır:

| Olay | Log Tipi | İçerik |
|------|----------|--------|
| Orchestrator kararı | `log_orchestrator_decision` | intent, seçilen agentlar, gerekçe |
| Agent çalışması | `log_agent_execution` | agent adı, süre (ms), başarı/hata |
| Retrieval sonucu | `log_retrieval_result` | sorgu, dönen kaynak sayısı, top skorlar |
| Plot üretimi | `log_plot_generation` | figür ID, parametre sayısı |

**Elasticsearch/Kibana entegrasyonu (`utils/es_logger.py`):**
- Her sorgu için benzersiz `trace_id` üretilir
- Tüm node geçişleri, agent kararları ve retrieval sonuçları anında Kibana'ya iletilir
- Bu sayede modelin düşünme süreci gerçek zamanlı olarak izlenebilir ve denetlenebilir

---

## 13. Teknoloji Yığını

| Katman | Teknoloji | Görev |
|--------|-----------|-------|
| **Orchestration** | LangGraph (StateGraph) | Node tabanlı çok-agent akış yönetimi |
| **LLM Backend** | Ollama (`llama3.2`) | Tüm LLM çağrısı (yerel, GPU/CPU) |
| **Vision (opsiyonel)** | Ollama (`llava`) | Figür görseli analizi |
| **Embedding** | `nomic-embed-text` (Ollama) | Semantik vektör üretimi |
| **Veritabanı** | PostgreSQL + pgvector | Yapılandırılmış veri + vektör indeksi |
| **DB Erişimi** | psycopg2 | Python–PostgreSQL bağlantısı |
| **Görsel Üretim** | Plotly | İnteraktif HTML grafikler |
| **PDF/TeX İşleme** | PyMuPDF (fitz), pylatexenc, regex | Kaynak parse ve dönüşüm |
| **UI** | Streamlit | Soru arayüzü + debug paneli |
| **Loglama** | Elasticsearch + Kibana | Gerçek zamanlı izlenebilirlik |
| **Dil** | Python 3.11+ | Tüm sistem |

---

## Metodolojinin Özeti

```
Veri Toplama    →  arXiv TeX + HEPData CSV
        ↓
Parsing         →  LaTeXParser: section, table, figure, equation
        ↓
DB Ingestion    →  PostgreSQL (sections, hep_tables, hep_figures, hep_bins)
        ↓
Embedding       →  nomic-embed-text → pgvector
        ↓
Kullanıcı Sorusu
        ↓
Mission Control →  Physics intent + agent öneri
        ↓
Router          →  Hangi agentlar? (max 4)
        ↓
Orchestrator    →  Text | Table | Figure | Equation | Terminologist
        ↓
Reasoning       →  Digits → Arguments → Reasoning
        ↓
Plotter         →  Sayısal veri → Plotly HTML
        ↓
Synthesis       →  Tüm kanıtlar → Tek tutarlı yanıt
        ↓
Control         →  Kalite kontrolü + Hard Stop
        ↓
Final Output    →  Metin cevabı + Kaynaklar + İnteraktif Grafik
```

---

*Son güncelleme: Şubat 2026*
