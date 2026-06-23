# Data Sources

HEP-CoPilot uses public reference data from HEPData and publication source material when available. These are reference data, not newly generated experimental data.

## Manuscript HEPData Records

| Record | Analysis | URL |
| --- | --- | --- |
| `INS2840007` | CMS HSCP analysis | <https://www.hepdata.net/record/ins2840007> |
| `INS2829524` | CMS displaced-jet LLP analysis | <https://www.hepdata.net/record/ins2829524> |
| `INS2933169` | CMS top-squark analysis | <https://www.hepdata.net/record/ins2933169> |

The GitHub repository contains code, configuration templates, tests, and reproducibility material. Experimental numerical values are obtained from HEPData CSV packages and should be cited as HEPData records and their associated publications.

## Repository Data Layout

The public repository keeps only the HEPData CSV folders needed for the manuscript case studies:

```text
data/
  hepdata/
    paper1_hscp/
      HEPData-ins2840007-v1-csv/
    paper2_displaced_llp/
      HEPData-ins2829524-v2-csv/
    paper3_top_squark/
      HEPData-ins2933169-v1-csv/
```

Full arXiv source packages, PDFs, author lists, CMS style files, funding spreadsheets, and generated outputs are not committed. If publication TeX sources are needed for a local ingestion experiment, download them from arXiv separately and keep them outside version control.

## Citation And Provenance

When a reconstructed plot or numerical comparison is produced, the response should preserve provenance:

- HEPData record identifier.
- Source CSV file or table name.
- Figure or table label when available.
- Publication or arXiv identifier when available.
