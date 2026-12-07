/**
 * Rich offline sample financial research dataset for instant exploration.
 */

export const SAMPLE_DATA = {
  research: {
    question: "Is Apple's services gross margin expansion sustainable amidst supply chain risk disclosures?",
    ticker: "AAPL",
    as_of: "2024-08-01T16:45:00Z",
    confidence: 0.57,
    report_markdown: `# Research Memorandum: AAPL (As of 2024-08-01)
## Executive Thesis: Services Margin Durability vs Supply Concentration

### 1. Structural Services Gross Margin Expansion
Services revenue grew **14% YoY to $22.3 billion**, with gross margin reaching **71.0% (+180 bps)**. The gross margin profile is supported by:
- Higher gross margin subscription revenue mix vs physical hardware.
- Operating leverage: operating expenses grew 9% YoY, trailing consolidated top-line growth of 11%.

### 2. Supply Chain & Hardware Concentration Risks
Item 1A Risk Factors indicate that a single contract manufacturer accounts for approximately **62% of hardware unit assembly**. While services revenue generates 71% gross margin, hardware volume remains the primary distribution engine for paid services.

### 3. Working Capital & Capital Efficiency
Working capital discipline improved substantially:
- Days Sales Outstanding (DSO) fell from 31 days to 26 days.
- Free cash flow conversion remained elevated, insulating against short-term FX volatility (-120 bps headwind).

### Conclusion & Generated Signals
We extract a **net positive stance** on structural margin expansion over a 21-day horizon, tempered by short-horizon supplier concentration disclosures.`,
    analysis: {
      ticker: "AAPL",
      as_of: "2024-08-01T16:45:00Z",
      management_tone: 0.42,
      findings: [
        {
          category: "trend",
          statement: "Services revenue accelerated +14% YoY reaching $22.3B with gross margins expanding 180 bps to 71.0%.",
          polarity: "positive",
          magnitude: 0.72,
          horizon_days: 21,
          evidence: [
            {
              chunk_id: "chunk_aapl_sec_01",
              doc_id: "doc_aapl_10q_2024q3",
              quote: "Services revenue grew 14% year over year to $22.3 billion, and services gross margin expanded 180 basis points to 71.0%. Management attributes expansion to subscription mix and digital advertising scale.",
              as_of: "2024-08-01T16:45:00Z",
              source_url: "https://www.sec.gov/edgar/data/320193/000032019324000084/aapl-20240801.htm"
            }
          ]
        },
        {
          category: "risk",
          statement: "Single manufacturing partner concentrated at 62% of unit hardware production volume.",
          polarity: "negative",
          magnitude: -0.50,
          horizon_days: 45,
          evidence: [
            {
              chunk_id: "chunk_aapl_sec_02",
              doc_id: "doc_aapl_10q_2024q3",
              quote: "A single contract manufacturer assembled approximately 62% of finished hardware units during the trailing nine months. Disruptions at supplier facilities would materially impair shipping capacity.",
              as_of: "2024-08-01T16:45:00Z",
              source_url: "https://www.sec.gov/edgar/data/320193/000032019324000084/aapl-20240801.htm"
            }
          ]
        },
        {
          category: "catalyst",
          statement: "Cash conversion cycle contracted with days sales outstanding reducing to 26 days from 31 days.",
          polarity: "positive",
          magnitude: 0.45,
          horizon_days: 14,
          evidence: [
            {
              chunk_id: "chunk_aapl_sec_03",
              doc_id: "doc_aapl_10q_2024q3",
              quote: "Operating expenses grew 9% year-over-year compared to 11% consolidated net revenue growth. Days sales outstanding improved to 26 days compared to 31 days in the prior year period.",
              as_of: "2024-08-01T16:45:00Z",
              source_url: "https://www.sec.gov/edgar/data/320193/000032019324000084/aapl-20240801.htm"
            }
          ]
        },
        {
          category: "trend",
          statement: "Foreign currency translation represented a 120 bps drag on net sales across EUR and JPY.",
          polarity: "negative",
          magnitude: -0.25,
          horizon_days: 30,
          evidence: [
            {
              chunk_id: "chunk_aapl_sec_04",
              doc_id: "doc_aapl_10q_2024q3",
              quote: "Foreign currency volatility accounted for a negative 120 basis point headwind on reported net sales, primarily driven by Japanese Yen and Euro depreciations.",
              as_of: "2024-08-01T16:45:00Z",
              source_url: "https://www.sec.gov/edgar/data/320193/000032019324000084/aapl-20240801.htm"
            }
          ]
        }
      ]
    },
    trail: {
      question: "Is Apple's services gross margin expansion sustainable amidst supply chain risk disclosures?",
      total_tokens: 1840,
      steps: [
        {
          index: 1,
          kind: "plan",
          thought: "Decomposed into subqueries: (1) Services segment gross margin and subscription mix drivers, (2) Contract manufacturing supply chain concentration disclosures, (3) Opex vs revenue elasticity.",
          started_at: "2024-08-01T16:45:00Z"
        },
        {
          index: 2,
          kind: "retrieve",
          thought: "Query: 'Services segment gross margin subscription advertising mix' [Point-in-Time as_of: 2024-08-01]",
          evidence_chunk_ids: ["chunk_aapl_sec_01", "chunk_aapl_sec_03"],
          tool_output: { latency_ms: 42.4, n_graph_edges: 3, retriever: "hybrid_rrf (dense: 0.55, bm25: 0.30, graph: 0.15)" },
          started_at: "2024-08-01T16:45:05Z"
        },
        {
          index: 3,
          kind: "retrieve",
          thought: "Query: 'Contract manufacturer volume concentration supplier facility risk' [Point-in-Time as_of: 2024-08-01]",
          evidence_chunk_ids: ["chunk_aapl_sec_02"],
          tool_output: { latency_ms: 38.1, n_graph_edges: 2, retriever: "hybrid_rrf (dense: 0.55, bm25: 0.30, graph: 0.15)" },
          started_at: "2024-08-01T16:45:10Z"
        },
        {
          index: 4,
          kind: "reason",
          thought: "Evidence confirms 180 bps services margin expansion to 71.0% with opex (+9%) trailing revenue (+11%). However, Item 1A highlights 62% hardware unit dependence on single assembler.",
          evidence_chunk_ids: ["chunk_aapl_sec_01", "chunk_aapl_sec_02", "chunk_aapl_sec_03"],
          started_at: "2024-08-01T16:45:15Z"
        },
        {
          index: 5,
          kind: "synthesise",
          thought: "Emitted 3 point-in-time compliant alpha hypotheses: LONG fundamental margin expansion (conf: 0.68), SHORT supply concentration risk (conf: 0.45), LONG working capital catalyst (conf: 0.58).",
          evidence_chunk_ids: ["chunk_aapl_sec_01", "chunk_aapl_sec_02", "chunk_aapl_sec_03"],
          started_at: "2024-08-01T16:45:20Z"
        }
      ]
    }
  },

  signals: [
    {
      signal_id: "sig_aapl_001",
      ticker: "AAPL",
      signal_type: "fundamental_trend",
      direction: "long",
      confidence: 0.68,
      calibrated_confidence: 0.64,
      rationale: "Services gross margin expanded 180 bps to 71.0% with opex growth (+9%) trailing top-line growth (+11%), confirming operating leverage and structural subscription revenue mix shift.",
      horizon_days: 21,
      generated_at: "2024-08-01T16:45:00Z",
      evidence: [
        {
          chunk_id: "chunk_aapl_sec_01",
          doc_id: "doc_aapl_10q_2024q3",
          quote: "Services revenue grew 14% year over year to $22.3 billion, and services gross margin expanded 180 basis points to 71.0%. Management attributes expansion to subscription mix and digital advertising scale.",
          as_of: "2024-08-01T16:45:00Z",
          source_url: "https://www.sec.gov/edgar/data/320193/000032019324000084/aapl-20240801.htm"
        },
        {
          chunk_id: "chunk_aapl_sec_03",
          doc_id: "doc_aapl_10q_2024q3",
          quote: "Operating expenses grew 9% year-over-year compared to 11% consolidated net revenue growth. Days sales outstanding improved to 26 days compared to 31 days in the prior year period.",
          as_of: "2024-08-01T16:45:00Z",
          source_url: "https://www.sec.gov/edgar/data/320193/000032019324000084/aapl-20240801.htm"
        }
      ]
    },
    {
      signal_id: "sig_aapl_002",
      ticker: "AAPL",
      signal_type: "risk_disclosure",
      direction: "short",
      confidence: 0.45,
      calibrated_confidence: 0.42,
      rationale: "Supplier concentration elevated with single contract assembler producing 62% of hardware volume, leaving supply chain fragile to regional manufacturing disruptions.",
      horizon_days: 45,
      generated_at: "2024-08-01T16:45:00Z",
      evidence: [
        {
          chunk_id: "chunk_aapl_sec_02",
          doc_id: "doc_aapl_10q_2024q3",
          quote: "A single contract manufacturer assembled approximately 62% of finished hardware units during the trailing nine months. Disruptions at supplier facilities would materially impair shipping capacity.",
          as_of: "2024-08-01T16:45:00Z",
          source_url: "https://www.sec.gov/edgar/data/320193/000032019324000084/aapl-20240801.htm"
        }
      ]
    },
    {
      signal_id: "sig_aapl_003",
      ticker: "AAPL",
      signal_type: "catalyst",
      direction: "long",
      confidence: 0.58,
      calibrated_confidence: 0.55,
      rationale: "Working capital efficiency accelerating: DSO contracted to 26 days from 31 days alongside inventory turn improvements, signaling resilient end-market channel sell-through.",
      horizon_days: 14,
      generated_at: "2024-08-01T16:45:00Z",
      evidence: [
        {
          chunk_id: "chunk_aapl_sec_03",
          doc_id: "doc_aapl_10q_2024q3",
          quote: "Operating expenses grew 9% year-over-year compared to 11% consolidated net revenue growth. Days sales outstanding improved to 26 days compared to 31 days in the prior year period.",
          as_of: "2024-08-01T16:45:00Z",
          source_url: "https://www.sec.gov/edgar/data/320193/000032019324000084/aapl-20240801.htm"
        }
      ]
    }
  ],

  backtest: {
    n_signals: 3,
    hit_rate: 0.667,
    mean_return: 0.0284,
    information_coefficient: 0.285,
    sharpe: 1.42,
    confidence_buckets: {
      "0.35-0.50": 0.0125,
      "0.50-0.65": 0.0298,
      ">=0.65": 0.0460
    },
    outcomes: [
      {
        signal_id: "sig_aapl_001",
        ticker: "AAPL",
        entry_date: "2024-08-02",
        exit_date: "2024-08-23",
        entry_price: 219.86,
        exit_price: 226.78,
        raw_return: 0.0315,
        excess_return: 0.0374,
        hit: true
      },
      {
        signal_id: "sig_aapl_002",
        ticker: "AAPL",
        entry_date: "2024-08-02",
        exit_date: "2024-09-16",
        entry_price: 219.86,
        exit_price: 216.32,
        raw_return: 0.0161,
        excess_return: -0.0082,
        hit: false
      },
      {
        signal_id: "sig_aapl_003",
        ticker: "AAPL",
        entry_date: "2024-08-02",
        exit_date: "2024-08-16",
        entry_price: 219.86,
        exit_price: 226.05,
        raw_return: 0.0282,
        excess_return: 0.0291,
        hit: true
      }
    ]
  }
};
