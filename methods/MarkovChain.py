"""
Author: technoteapot
Date: 12/8/2026
This will contain the rudimentary markov chain model of generating text and words as an example of a rather poor method

from collections import defaultdict
"""
#the way this works is it relies on a dictionary created with kgrams
#    the key is the kgram
 #       the value is a second dictionary
  #          the keys for that are the following character, or word (token)
   #         the value is the number of times that particular token follows the kgram"""
from collections import defaultdict
import random

class markov:

    #constructor for the markov model
    def __init__(self, kGramLength: int, mode: int):
        self.kLength = kGramLength
        #make the empty markovModel
        self.MarkovModel: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        #leave it empty because the training will happen somewhere else
        #the mode will determine the model will process tokens as individual chars or as full words
        #mode 0 is chars mode 1 is words
        self.mode = mode

    #train the markov model on an input string, this can be called multiple times to add training to the model on multiple strings
    def train(self, data: str):
        #first get the length of the input
        length = len(data)
        #branch based on the mode
        if self.mode == 0:
            tokens = list(data)
            #token is char
            gamer = 0
            #start by making the string 'cricular' this is for like thoroughness in training and for the end
            #appends the first kLength characters to the end of the string, without changing the length we took earlier
            data = data + data[:self.kLength]
            #now for the training loop:
            i = 0 #counter
            for i in range(length):
                #since this is a nested dictionary, it uses the current kgram to index into the the dictionary at that key, then gets the next character after it and adds 1 to the occurences of that character
                self.MarkovModel[data[i:self.kLength + i]][data[i + self.kLength]] += 1

    #generate a selection of text, beginning with the passed in kgram, of length output length
    def generate(self, startingKgram: str, outputLength: int):
        #make sure the startingKgram is a legal length
        if len(startingKgram) != self.kLength:
            print("ERROR: startingKgram length MUST match the kgram length of the created markov model")
            return
        #starting with the input kgram bc that's the starting kgram
        outputString = startingKgram
        currentKgram = startingKgram
        #main generation loop:
        while len(outputString) < outputLength:
            outputString = outputString + self.pick_next(currentKgram)
            #shift the current kgram. This gets the last [self.KLength] characters from the back of the string because of the negative
            currentKgram = outputString[-self.kLength:]
        return outputString


    #pick the next character randomly after the passed in kgram
    def pick_next(self, kgram: str):
        counts = self.MarkovModel[kgram]
        tokens = list(counts.keys())
        weights = list(counts.values())
        return random.choices(tokens, weights=weights)[0]

#because of time constraints I'm pivoting to the real project I want to do, instead of remaking this
#this might be revisited later but for now it's just getting commented out and unfinished