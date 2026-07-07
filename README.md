# 📐 Technische Schwingungslehre – Dynamic Simulation Framework

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/framework-ipycanvas-orange.svg)](https://ipycanvas.readthedocs.io/)
[![Semester](https://img.shields.io/badge/Semester-Sommersemester_2025-red.svg)]()

**Authors:** János Zierath & Yusheng Su  
**Institution:** Lehrstuhl für Technische Mechanik/Dynamik, Fakultät für Maschinenbau und Schiffstechnik  
**Programs:** Master-Studiengänge (Maschinenbau, Biomedizinische Technik, Mechatronik)  

This repository hosts an interactive simulation and physics-based animation engine developed for the Master-level course **Technische Schwingungslehre**. 

The framework bridges theoretical mechanics and computing by turning abstract differential equations of motion into **real-time, interactive vector graphics** directly inside Jupyter Notebooks.

---

## 🚀 Key Simulations & Features

The repository provides a modular architecture to simulate, analyze, and visualize single and multi-degree-of-freedom ($n$-DOF) dynamic systems. The codebase includes scripts to **laden** (load) and render the following structural dynamic exercises:

* **Übung 1: Schwingtisch 1DOF** (Harmonic Oscillations)
* **Übung 2: Schwingtisch Tilger** (Tuned Mass Dampers / Multi-DOF Matrix Systems)
* **Übung 3: Modale Koordinaten** (Modal Decoupling & Eigensolver Verifications)
* **Übung 4-6: Schwingungen kontinuierliche Systeme** (Continuous Vibration Fields)
* **Übung 7: Näherungsverfahren** (Approximation Methods)
* **Übung 8: Stabelement FEM** (Finite Element Formulations)

---

## 🛠️ How It Works: Under the Hood

Instead of relying on computationally heavy, non-transparent commercial software, this framework evaluates and renders structural dynamic components **dynamisch** (dynamically) from scratch using a highly efficient open-source stack:

### 1. Mathematical Core (`NumPy` / `SciPy` / `Math`)
The physical backbone. It avoids symbolic complexity by setting up system matrices, computing eigenvalues, and solving differential equations over continuous time vectors (e.g., `np.linspace`).

### 2. Vector Pipelines (`src.utils.helper`)
Specialized geometric rendering modules (such as `ghetto_feder_daempfer_element_top` and `spring_module`). These modules dynamically map physical coordinates to canvas pixels, generating multi-point meshes for springs and bounds for damper cylinders.

---

## 💻 Local Installation & Setup

Follow these steps to clone the repository, configure an isolated environment, and execute the simulations on your laptop.

### 1. Clone the Repository
Open your terminal (or Git Bash) and execute:
```bash
git clone https://github.com/YOUR_USERNAME/Structural-Dynamics.git
cd Structural-Dynamics
```

### 2. Configure Your Virtual Environment
Create a clean virtual environment (`.venv`) to isolate dependencies, ensuring all libraries remain **kompatibel** (compatible) without polluting your global Python path.

```powershell
# Create the virtual environment
python -m venv .venv

# Activate it (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Activate it (Mac/Linux Bash)
source .venv/bin/activate
```

### 3. Install Required Dependencies
Install the exact numerical and user-interface stack required by the execution rendering loops:
```bash
pip install numpy scipy matplotlib ipywidgets==8.1.8 ipycanvas==0.12.0 ipympl==0.9.5
```

### 4. Setting the System Path in Jupyter
When opening the notebooks, ensure your active notebook kernel points directly to your newly created `.venv`. 

---
