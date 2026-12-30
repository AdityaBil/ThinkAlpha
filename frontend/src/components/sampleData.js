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
  },

  modelCard: {
    schema_version: "2.0",
    runtime_loaded: true,
    methodology: {
      target: "CAPM Jensen's alpha: (R_i - R_f) - beta_vasicek * (R_m - R_f), cross-sectionally demeaned per rebalance date",
      beta_estimator: "Vasicek empirical-Bayes shrunk 60d/252d OLS beta using real ^IRX 13-week T-Bill daily risk-free rate",
      validation: "6 expanding-window purged walk-forward folds (32-calendar-day purge gap > 21-trading-day horizon, 94 non-overlapping OOS months)",
      portfolio: "Non-overlapping long/short top/bottom 20% quantile, 10 bps round-trip turnover cost",
      runtime_serving: "Pure NumPy dot product (<2 ms, zero PyTorch required on Render Starter 512 MB RAM); non-US tickers default fundamental z-scores to 0.0.",
      universe_limitation: "Current US large-cap membership (118 SEC-filing tickers) carries known survivorship bias relative to CRSP/Compustat point-in-time constituents. All SEC EDGAR XBRL facts strictly obey filed <= decision_date; joint_hgb_orth reaches nominal CS IC significance (t=+2.44, p=0.015), while exported linear joint_ridge_orth earns Net Sharpe +0.63 and is EB-damped ×0.50."
    },
    dataset: {
      tickers_used: 118,
      tickers_with_sec_fundamentals: 118,
      total_samples: 14748,
      unique_rebalance_dates: 125,
      start_date: "2016-06-17",
      end_date: "2026-10-27"
    },
    folds: [
      { train_end: "2018-12-17", test_start: "2019-01-18", test_end: "2020-03-20" },
      { train_end: "2020-03-20", test_start: "2020-04-21", test_end: "2021-06-21" },
      { train_end: "2021-06-19", test_start: "2021-07-21", test_end: "2022-09-20" },
      { train_end: "2022-09-17", test_start: "2022-10-19", test_end: "2023-12-20" },
      { train_end: "2023-12-22", test_start: "2024-01-23", test_end: "2025-03-26" },
      { train_end: "2025-03-24", test_start: "2025-04-25", test_end: "2026-10-27" }
    ],
    beta_panel_note: "10y US panel: 252d OLS/Vasicek beta beats 60d by +0.05 R², and 60d Vasicek beats raw 60d OLS & constant 1.0.",
    beta_forecast_benchmark: {
      "constant_1.0": { rmse: 0.7508, mae: 0.5637, r2: -0.0226, corr: 0.0 },
      trailing_ols_60d: { rmse: 0.5851, mae: 0.4257, r2: 0.3789, corr: 0.6323 },
      blume_adjusted: { rmse: 0.5821, mae: 0.4211, r2: 0.3853, corr: 0.6321 },
      vasicek_eb_shrunk: { rmse: 0.5814, mae: 0.4176, r2: 0.3867, corr: 0.6224 },
      vasicek_252d_eb: { rmse: 0.5599, mae: 0.4033, r2: 0.4313, corr: 0.6617 },
      trailing_ols_252d: { rmse: 0.5566, mae: 0.4022, r2: 0.4379, corr: 0.664 }
    },
    single_factor_audit: {
      revenue_yoy: { cs_ic_mean: 0.0288, cs_ic_nw_tstat: 2.06, ex_post_alpha_nw_tstat: 0.937 },
      neg_sloan_accruals: { cs_ic_mean: 0.0175, cs_ic_nw_tstat: 1.61, ex_post_alpha_nw_tstat: 2.232 },
      gross_profitability: { cs_ic_mean: 0.0147, cs_ic_nw_tstat: 1.087, ex_post_alpha_nw_tstat: 1.905 },
      mom_12_1_resid: { cs_ic_mean: 0.0139, cs_ic_nw_tstat: 0.949, ex_post_alpha_nw_tstat: 0.581 },
      eps_sue_same_filing: { cs_ic_mean: 0.0074, cs_ic_nw_tstat: 0.82, ex_post_alpha_nw_tstat: -0.47 },
      sue_ni_yoy: { cs_ic_mean: 0.0061, cs_ic_nw_tstat: 0.605, ex_post_alpha_nw_tstat: -0.502 }
    },
    alpha_benchmark_oos: {
      capm_only_zero_alpha: { cs_ic_mean: 0.0, cs_ic_nw_tstat: 0.0, cs_ic_pvalue: 1.0, annualized_net_sharpe: 0.0, annualized_net_return: 0.0, ex_post_portfolio_beta: 0.0, period_hit_rate: 0.0 },
      momentum_12_1_resid: { cs_ic_mean: 0.0111, cs_ic_nw_tstat: 0.626, cs_ic_pvalue: 0.5315, annualized_net_sharpe: 0.129, annualized_net_return: 0.011, ex_post_portfolio_beta: -0.0353, period_hit_rate: 0.5 },
      reversal_21d_resid: { cs_ic_mean: 0.0066, cs_ic_nw_tstat: 0.386, cs_ic_pvalue: 0.6998, annualized_net_sharpe: -0.214, annualized_net_return: -0.015, ex_post_portfolio_beta: 0.0005, period_hit_rate: 0.4681 },
      low_idio_vol: { cs_ic_mean: -0.0182, cs_ic_nw_tstat: -1.249, cs_ic_pvalue: 0.2117, annualized_net_sharpe: -0.867, annualized_net_return: -0.0488, ex_post_portfolio_beta: -0.0471, period_hit_rate: 0.4468 },
      quality_pead_eqw: { cs_ic_mean: 0.0145, cs_ic_nw_tstat: 0.975, cs_ic_pvalue: 0.3297, annualized_net_sharpe: 0.223, annualized_net_return: 0.014, ex_post_portfolio_beta: -0.0337, period_hit_rate: 0.5319 },
      fundamental_ridge_orth: { cs_ic_mean: 0.0072, cs_ic_nw_tstat: 0.473, cs_ic_pvalue: 0.6365, annualized_net_sharpe: -0.029, annualized_net_return: -0.0018, ex_post_portfolio_beta: 0.0078, period_hit_rate: 0.5213 },
      quant_ridge_orth: { cs_ic_mean: 0.0244, cs_ic_nw_tstat: 1.87, cs_ic_pvalue: 0.0615, annualized_net_sharpe: 0.603, annualized_net_return: 0.0334, ex_post_portfolio_beta: 0.0451, period_hit_rate: 0.5638 },
      joint_ridge_orth: { cs_ic_mean: 0.012, cs_ic_nw_tstat: 1.026, cs_ic_pvalue: 0.3051, annualized_net_sharpe: 0.631, annualized_net_return: 0.0353, ex_post_portfolio_beta: 0.0533, period_hit_rate: 0.5745 },
      joint_hgb_orth: { cs_ic_mean: 0.024, cs_ic_nw_tstat: 2.441, cs_ic_pvalue: 0.0146, annualized_net_sharpe: 0.188, annualized_net_return: 0.0091, ex_post_portfolio_beta: 0.0461, period_hit_rate: 0.5426 }
    },
    selected_model: {
      name: "capm-vasicek-joint_ridge_orth-10y-v2",
      family: "joint_ridge_orth",
      feature_mode: "quant_fundamental",
      n_features: 25,
      empirical_bayes_shrinkage_factor: 0.5,
      statistically_significant_at_95pct: false,
      oos_metrics: { cs_ic_mean: 0.012, cs_ic_nw_tstat: 1.026, cs_ic_pvalue: 0.3051, annualized_net_sharpe: 0.631, annualized_net_return: 0.0353, period_hit_rate: 0.5745 },
      top_feature_weights: [
        { feature: "ann_total_vol", weight: 0.000475 },
        { feature: "revenue_yoy", weight: 0.000475 },
        { feature: "vol_trend_21_60", weight: 0.000449 },
        { feature: "return_skew_60d", weight: -0.000424 },
        { feature: "neg_sloan_accruals", weight: 0.000312 },
        { feature: "r_squared", weight: -0.000281 },
        { feature: "capm_resid_mom_120d", weight: 0.000258 },
        { feature: "gross_profitability", weight: 0.000238 }
      ]
    }
  }
};
