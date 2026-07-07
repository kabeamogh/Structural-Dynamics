# Technische Schwingungslehre – Dynamic Simulation Framework
This repository contains the interactive simulation and physics-based animation engine developed for the Master-level course Technische Schwingungslehre (Mechanical Engineering, Biomedical Engineering, and Mechatronics) at the Faculty of Mechanical Engineering and Marine Technology.

The framework turns abstract differential equations of motion into interactive vector graphics directly inside Jupyter Notebooks.

# 🚀 Key Simulations & FeaturesThe repository provides a complete, modular architecture to simulate and visualize single and multi-degree-of-freedom ($n$-DOF) systems. The code structure contains the scripts to laden (load) and render structural dynamic exercises, including:

Übung 1: Schwingtisch (1-DOF Harmonic Oscillations)
Übung 2: Schwingtisch mit Tilger (Tuned Mass Dampers using Multi-DOF Matrix Systems)
Übung 3: Modale Koordinaten (Modal Decoupling & Eigensolver Verifications)

# 🛠️ How It Works: Under the Hood

Instead of relying on heavy, non-transparent commercial black-box software, this project renders structural dynamic components dynamisch using pure canvas manipulation via a low-overhead stack:

Mathematical Core (NumPy / SciPy): Evaluates complex frequencies, matrices, or integrates differential equations step-by-step using continuous time vectors.

Vector Pipelines (src.utils.helper): Specialized geometric modules (like ghetto_feder_daempfer_element_top and spring_module) dynamically calculate multi-point zig-zag meshes for springs and floating bounds for mechanical damper cylinders.

Asynchronous Rendering Loop (ipycanvas & asyncio): Utilizes an async frame scheduler to update coordinates while leveraging hold_canvas blocks to sperren (lock) frame updates, completely eliminating screen flickering during redrawing tasks.

# 💻 Local Installation & Setup
Follow these setup routines to clone this environment directly onto your local system.

1. Clone the Repository
Open a terminal (or Git Bash) and pull the project:

# Bash

git clone https://github.com/YOUR_USERNAME/Maschinendynamik_Repo.git
cd Maschinendynamik_Repo

2. Configure Your Environment
Create an isolated python virtual environment (.venv) to ensure package versions are kompatibel (compatible) and avoid path pollution:

# Create the environment
python -m venv .venv

# Activate it (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Activate it (Mac/Linux Bash)
source .venv/bin/activate
3. Install Required Dependencies
Install the precise computational and rendering suite. The core UI widgets rely strictly on specific package releases:

# Bash
pip install numpy scipy matplotlib ipywidgets==8.1.8 ipycanvas==0.12.0 ipympl==0.9.5

