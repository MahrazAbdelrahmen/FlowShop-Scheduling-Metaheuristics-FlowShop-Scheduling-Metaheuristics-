Flow Shop Scheduling Metaheuristics
-----------------------------------

Project Date: March 13, 2025


1. Project Overview
-------------------
This project focuses on solving the Flow Shop Scheduling Problem (FSP) using various metaheuristic optimization techniques. 
The implemented algorithms include:

- Iterated Local Search (ILS)
- Simulated Annealing (SA)
- Microcanonical Annealing (MCA)

The objective is to minimize the makespan (total completion time) for different scheduling instances and benchmark the performance of the implemented algorithms.


2. Folder Structure
-------------------

Root Directory
│
├── Code/
│   ├── FSP_MetaHeuristics.ipynb
│   ├── FSP_MetaHeuristics.py
│   ├── visualization.ipynb
│   ├── Utils.py
│   ├── GenerateLatex.ipynb
│   ├── requirements.txt
│   └── __pycache__/
│
└── Documents/
    ├── results.tex
    ├── results.pdf
    ├── FSP_MetaHeuristics.html
    └── flowshop_results.html


3. Code Directory
-----------------

Description of files included in the "Code" folder:

- FSP_MetaHeuristics.ipynb  
  A Jupyter Notebook containing full documentation and implementation details of the metaheuristic algorithms, 
  as well as the Flow Shop problem instances used for testing.

- FSP_MetaHeuristics.py  
  A Python module providing reusable implementations of the metaheuristic algorithms for import into other notebooks.

- visualization.ipynb  
  A Jupyter Notebook designed to visualize in real-time the progress and performance of benchmarking experiments 
  across various instances. The notebook also exports interactive HTML reports.

- Utils.py  
  Contains utility functions for instance generation, computation of the makespan, and other helper methods used 
  by the main algorithms.

- GenerateLatex.ipynb  
  A notebook that automatically generates sections of the report or documentation in LaTeX format, 
  including benchmark tables and summarized results.

- requirements.txt  
  Lists the Python dependencies required to run all notebooks and scripts.

- __pycache__/  
  Automatically generated directory containing compiled Python bytecode files to improve import speed.


4. Documents Directory
----------------------

Description of files included in the "Documents" folder:

- results.tex and results.pdf  
  The LaTeX source file (`results.tex`) contains all test results and benchmarking data. 
  Compiling it produces the final PDF report (`results.pdf`).

- FSP_MetaHeuristics.html  
  An exported HTML version of the main notebook, providing an accessible overview of the algorithms and instances used.

- flowshop_results.html  
  An interactive HTML report summarizing the results and performance of the algorithms after running all tests.


5. Dependencies and Execution
-----------------------------

To run the project, ensure all dependencies in `requirements.txt` are installed:

    pip install -r requirements.txt

Then, open and execute the notebooks in the following order:

1. `FSP_MetaHeuristics.ipynb` — to initialize algorithms and run experiments.
2. `visualization.ipynb` — to visualize and export results.
3. `GenerateLatex.ipynb` — to generate LaTeX reports automatically.

All results will be exported to the `Documents/` directory.


6. Summary
----------

This project demonstrates how metaheuristic optimization methods such as Iterated Local Search, 
Simulated Annealing, and Microcanonical Annealing can be applied effectively to the Flow Shop Scheduling Problem. 
It provides a reproducible framework for experimentation, visualization, and reporting, enabling easy comparison 
of algorithmic performance across multiple instances.

