# Running the simulation in VS Code

1. [Clone the repository](../README.md#1-clone-the-repository). In VS Code, open the folder containing `run_scenarios.py` and `requirements.txt`.
2. Install the Python extension from Microsoft.
3. Open **Terminal → New Terminal**. Follow steps 2 and 3 of the [setup instructions](../README.md#run-from-a-fresh-clone). If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` for each command.
4. Open the command palette with **Ctrl+Shift+P** or **Cmd+Shift+P** and run **Python: Select Interpreter**. Choose the interpreter in `.venv`.
5. Open a new terminal and run `python -c "import sys; print(sys.executable)"`. Check that the path points into the project's `.venv`.
6. [Check the setup and validate the model](../README.md#4-check-the-setup-and-validate-the-model) before starting a long run.

## Inspect one timestep

1. In `planetesimal_sim/integrator.py`, set a breakpoint on the first half-kick in `Simulation.step`.
2. Open `check_setup.py` and choose **Run and Debug → Python Debugger → Python File**.
3. At the breakpoint, inspect `st["pos"]` and `st["vel"]`. Use **F10** to follow the first half-kick, collision handling, drift, force evaluation and second half-kick.
4. Disable the breakpoint and continue with **F5**.

## Working with long runs

See the [production commands](../README.md#5-run-the-four-main-scenarios). If editor indexing slows down, exclude the output directory from the VS Code file watcher. Keep previous runs and use a separate output directory for new experiments.
