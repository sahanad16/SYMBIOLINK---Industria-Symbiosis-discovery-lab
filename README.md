# SymbioLink – Industrial Symbiosis Discovery Lab

**An AI-Assisted Platform for Discovering Industrial Resource Exchange Opportunities**

## Overview

SymbioLink is a Python-based web application designed to identify potential resource-sharing opportunities between industries.

In traditional industrial processes, one company's waste or unused resources may become valuable raw materials for another company. SymbioLink aims to support this concept through an intelligent platform that connects potential suppliers and buyers based on material compatibility, resource availability, distance, and pricing conditions.

The application combines Natural Language Processing (NLP), rule-based reasoning, heuristic scoring, optimization techniques, and network analysis to support industrial symbiosis discovery.

## Key Features

- **Business & Resource Management:** Add and manage industrial businesses, available resources, and material requirements.
- **AI-Based Discovery:** Identify potential supplier-buyer matches using TF-IDF and cosine similarity.
- **Rule-Based Compatibility:** Apply predefined material compatibility rules to screen potential exchanges.
- **Compatibility Scoring:** Calculate heuristic scores using text similarity, quantity coverage, distance, and price conditions.
- **Resource Allocation Optimization:** Use linear programming to optimize resource allocation based on supply and demand constraints.
- **Network Explorer:** Visualize possible resource exchanges and explore connections between businesses.
- **Scenario Lab:** Modify supply, demand, and transportation-cost assumptions to examine alternative allocation scenarios.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Streamlit | Interactive web interface |
| SQLite | Database management |
| Pandas | Data handling |
| Scikit-learn | TF-IDF and cosine similarity |
| SciPy | Linear programming optimization |
| NetworkX | Network construction and path analysis |
| Plotly | Interactive visualizations |

## AI Techniques and Methodology

SymbioLink combines multiple computational techniques:

1. **Natural Language Processing:** TF-IDF converts resource descriptions into numerical representations, while cosine similarity measures textual similarity between supplier and buyer descriptions.
2. **Knowledge Representation:** A predefined compatibility dictionary stores material-category relationships.
3. **Rule-Based Reasoning:** The system checks material compatibility using predefined rules.
4. **Heuristic Scoring:** Potential matches are evaluated using a manually designed scoring formula that considers multiple factors.
5. **Optimization:** Linear programming is used to calculate resource allocations under supply and demand constraints.
6. **Graph Analysis:** NetworkX represents businesses as nodes and potential resource exchanges as directed edges.

**Note:** The current application uses NLP, predefined rules, and heuristic decision logic. It does not use a separately trained machine-learning prediction model.

## Application Modules

| Module | Description |
|---|---|
| Overview | Introduction and project summary |
| Business & Resources | Manage businesses and resources |
| AI Discovery | Find potential resource exchange matches |
| Network Explorer | Explore business connections |
| Scenario Lab | Test changes in supply, demand, and cost |
| Project Guide | Understand the application's workflow |

## Installation and Setup

### Prerequisites

- Python installed on your system
- Git
- A code editor such as Visual Studio Code

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the Project Folder

```bash
cd SymbioLink
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

If execution is restricted, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

## Database

SymbioLink uses SQLite to store business and resource information.

The application initializes the database and inserts demonstration data when the database is empty.

## Project Applications

- Identifying potential industrial waste-to-resource exchanges.
- Supporting circular economy initiatives.
- Encouraging resource efficiency and reuse.
- Exploring industrial resource-sharing networks.
- Evaluating alternative resource allocation scenarios.

## Limitations

- Demonstration businesses and data are illustrative.
- Material compatibility is based on predefined rules and does not establish chemical or physical safety.
- Distance values use predefined demonstration distances and fallback assumptions, not live GPS or routing data.
- Compatibility scores are heuristic decision-support scores, not probabilities or verified accuracy measurements.
- Actual industrial exchanges require independent technical, environmental, safety, and regulatory assessment.

## Future Enhancements

- Integration with real industrial datasets.
- Improved geographical distance and transportation analysis.
- More advanced material compatibility assessment.
- Integration of trained machine-learning models.
- Deployment for wider industrial use.



## Conclusion

SymbioLink demonstrates how artificial intelligence techniques, optimization algorithms, and network analysis can be combined to support industrial symbiosis. By identifying potential resource exchanges between businesses, the platform promotes resource efficiency and provides a computational approach to exploring circular economy opportunities.

---

**Developed as an academic Artificial Intelligence project.**
