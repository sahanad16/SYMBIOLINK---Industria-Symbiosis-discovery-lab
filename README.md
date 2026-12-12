# SymbioLink — Industrial Symbiosis Discovery Lab

## Install (Windows / VS Code terminal)

Python 3.10–3.12 recommended.

```bash
py -3.12 -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `py -3.12` is not recognized, use `python -m venv .venv`.

## Run

```bash
python -m streamlit run app.py
```

Open the local URL shown in the terminal, usually http://localhost:8501.

## Features
- SQLite persistence for businesses and multiple resource records
- Demonstration data seeded on first run
- Business registration, extra resource records and deletion
- TF-IDF text similarity
- Material-category compatibility knowledge base
- Quantity, unit, distance and price checks
- Ranked candidate recommendations with explanations
- SciPy linear programming allocation under supply and demand capacity constraints
- NetworkX graph and multi-company path discovery
- Interactive what-if scenario lab
- CSV exports and project/viva guide

## Limitations
The category map is a simplified demonstration knowledge base. TF-IDF is a lightweight NLP baseline, not a domain-trained model. Scores are heuristic rankings, not probabilities. Industrial area distances are illustrative. The scenario freight multiplier is not a freight quotation. The app does not validate chemical composition, contamination, process suitability, safety or regulatory compliance. All proposed exchanges require expert validation.

The app creates `symbiolink.db` in the project folder. Keep this file to preserve data. Use **Restore demo data** in the sidebar to clear the current database and reload the fictional examples.

### Industrial area coverage
The Business & Resources registration form includes a searchable list of industrial areas across multiple Indian states, plus an “Other / enter manually” option for areas not yet listed. When using the manual option, enter the industrial area, city and state.

### Manual industrial-area entry
The registration form accepts any industrial area across India. Type a custom location in **Or enter ANY industrial area manually**; the typed value takes priority over the suggested dropdown selection and is saved as the business location. Selecting **Other / enter manually** still requires a typed location.

### Visual theme
The interface uses a high-contrast navy and amber design system with the Inter typeface. All body text meets WCAG AAA contrast (7:1 or better) on its background. The hero banner is pure CSS, so no image download is needed. Theme settings live in `.streamlit/config.toml` and the styling block at the top of `app.py`. Inter loads from Google Fonts when online and falls back to system fonts offline.
