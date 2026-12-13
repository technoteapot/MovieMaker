"""
Author: technoteapot
Date: 11/30/2026
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent / "methods" / "rating_lstm"))
from methods.rating_lstm.generate import make_script

#the rating would constrain based on what rating we want to target for the generation
#thew temperature is how random the sampling is intended to be for the generation, 0.5 being super non random, and 1.5 being really really random
def main():
    #this is our actual main for the project, here I can make it however interactive I want,
    make_script(
        [1.0, 5.0,10.0], #ratings
        "DETECTIVE1: There's been a crime here!\nDETECTIVE2: Look at this evidence over here.\n", #prompt
        500,  #output length
        [0.1, 0.5, 1.0, 1.5, 2.0], #temperatures
        ["best.pt","1024seq_10000step_4patience_0.2dropout.pt", "512Seq_7500Step_4Patience_0.4Dropout"] #training files to run off
    )
    #maybe putting prints in the other file will make it readable


if __name__ == "__main__":
    main()