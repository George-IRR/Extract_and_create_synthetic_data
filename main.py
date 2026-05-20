import sys
from pipeline.config import init_dirs
from pipeline.step1_extract import run_extraction
from pipeline.step2_refine import run_refinement
from pipeline.step3_tone_removal import run_tone_removal
from pipeline.step4_compose import run_composition

def main():
    init_dirs()
    while True:
        print("\n--- Pipeline Menu ---")
        print("1. Extract Objects (HSV Selector)")
        print("2. Detect & Refine Shapes")
        print("3. Remove Tone (HSV Tuner)")
        print("4. Generate Synthetic Dataset")
        print("0. Exit")
        
        choice = input("Select step: ").strip()

        if choice == '1':
            run_extraction()
        elif choice == '2':
            run_refinement()
        elif choice == '3':
            run_tone_removal()
        elif choice == '4':
            run_composition()
        elif choice == '0':
            sys.exit(0)
        else:
            print("Invalid sequence.")

if __name__ == "__main__":
    main()