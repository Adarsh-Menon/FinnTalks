# Public filing sources

The default pilot uses these downloaded sources:

- [Apple FY2024 Form 10-K PDF](https://cdn.kscope.io/a6ac3148f61462e1b7d60719ee317ef9.pdf)
  and [SEC filing index](https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/0000320193-24-000123-index.htm).
- [GE Aerospace FY2024 annual report, including Form 10-K](https://www.geaerospace.com/sites/default/files/geaerospace_2024annualreport.pdf).

Additional sources recorded for expansion:

- [Microsoft FY2024 Form 10-K PDF](https://microsoft.gcs-web.com/static-files/1c864583-06f7-40cc-a94d-d11400c83cc8).
- [Honeywell FY2024 annual report](https://investor.honeywell.com/static-files/98bf174f-edb5-4dfe-8f24-1455590edbcb).

The Microsoft and Honeywell PDF endpoints returned HTTP 403 during setup, so they
are excluded from the default corpus and no scores are claimed for them. Microsoft's
[official downloadable Word document](https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/MSFT_FY24Q4_10K)
was reachable and is retained locally in `data/reference/`, but the current parser
accepts PDFs only. No substitute source text or synthetic filing is used.
