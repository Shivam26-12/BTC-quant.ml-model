import os
import subprocess
import sys

def run_script(script_name):
    """Helper to run a script and check for success."""
    print(f"\n" + "="*60)
    print(f"RUNNING: {script_name}")
    print("="*60)
    
    # Using sys.executable ensures the script runs in your current (venv)
    result = subprocess.run([sys.executable, script_name], capture_output=False)
    
    if result.returncode != 0:
        print(f"!!! Error in {script_name}. Aborting pipeline. !!!")
        sys.exit(1)

def main():
    print("█"*65)
    print("      PS-04 BTC QUANT: END-TO-END SYSTEM START")
    print("█"*65)

    # --- STEP 1: TASK 1 (THE NEURAL BRAIN) ---
    # Goal: High-resolution forecasting with 1190.93 MSE
    run_script("model_task1.py")

    # --- STEP 2: TASK 2 (THE STRATEGIC GENERAL) ---
    # Goal: Macro trend identification using Daily/Hourly data
    run_script("model_task2.py")

    # --- STEP 3: FINAL STRATEGY AUDIT ---
  

    print("\n" + "█"*65)
    print("      ALL TASKS COMPLETE: AUDIT REPORT GENERATED")
    print("█"*65)
    print("Next Steps:")
    print("1. Review 'task1_complete_audit_full.png' for MSE validation.")
    print("2. Check terminal for Strategy Returns and Sharpe Ratio.")
    print("3. Ensure 'AutogluonModels/' folder is included in submission.")

if __name__ == "__main__":
    main()