# Same line, different context

Six invented conversations, run in the local demo with seed 123 and the default "not sure" level of 0.65. In each pair
Ana says the same line after different news from Kai. These are illustrations, not an evaluation, and every output is
shown as it appeared.

The top emotion did not change in any pair. Context moved the probabilities, and in pair 3 it moved confidence below the
"not sure" level.

**Pair 1.** Surprise both times. Joy is 19% after good news and 2% after bad news.

![Pair 1: "I can't believe it!" is surprise at 68% after a job offer and surprise at 85% after a stolen car](images/context/pair-1-cant-believe-it.png)

**Pair 2.** Almost no effect: surprise at 86% and 88%.

![Pair 2: "Are you serious?" is surprise at 86% after a deleted project and surprise at 88% after a free trip](images/context/pair-2-are-you-serious.png)

**Pair 3.** Sadness at 84% after a loss. After happy news the best guess is still sadness, which looks wrong, but the
demo answers "Not sure".

![Pair 3: "I don't know what to say." is sadness at 84% after a pet's death and "Not sure", with sadness at 65%, after a family visit](images/context/pair-3-dont-know-what-to-say.png)
