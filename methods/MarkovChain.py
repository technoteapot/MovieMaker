"""
Author: technoteapot
Date: 12/8/2026
This will contain the rudimentary markov chain model of generating text and words as an example of a rather poor method
"""

"""
the way this works is it relies on a dictionary created with kgrams
    the key is the kgram
        the value is a second dictionary
            the keys for that are the following character, or word (token)
            the value is the number of times that particular token follows the kgram"""

class markov:

    #constructor for the markov model
    def __init__(self, kGramLength: int, mode: int):
        self.kLength = kGramLength
        #make the empty markovModel
        self.MarkovModel: dict[str, dict[str, int]] = {}
        #leave it empty because the training will happen somewhere else
        #the mode will determine the model will process tokens as individual chars or as full words
        #mode 0 is chars mode 1 is words
        self.mode = mode

    #train the markov model on an input string
    def train(self, data: str):
        #first get the length of the input
        length = len(data)
        #branch based on the mode
        if self.mode == 0:
            #token is char
            gamer = 0