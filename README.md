# Reading the Fed: FOMC Minutes as Data

**ECON 3916: Applied Machine Learning for Economists, Lab 23**

## Objective

I turned 26 years of Federal Open Market Committee (FOMC) minutes into numbers, so I could see which words set each meeting apart and how the tone of the minutes changed over time.

## Data

- The minutes of 243 FOMC meetings, from 2 February 2000 to 29 July 2026, taken from the HuggingFace dataset `vtasca/fomc-statements-minutes` (a copy saved on 4 October 2026)
- Each meeting's minutes run about 7,118 words on average, from 3,237 to 14,364

## Methodology

- **Text cleaning:** I lowercased the text, kept only letters, split it into words, dropped stop words and words of one or two letters, and lemmatized each word to its dictionary form with NLTK's WordNet lemmatizer. After cleaning, the first meeting's minutes had 4,832 tokens.
- **TF-IDF matrix:** I used scikit-learn's `TfidfVectorizer` on single words and two-word pairs. I kept terms that appear in at least 5 meetings and in no more than 85% of them, up to 5,000 terms. This gave a matrix of 243 documents by 5,000 terms, with 69.14% of its entries zero.
- **TF-IDF by hand:** I worked out the textbook formula (a word's share of a document's tokens × ln(number of documents / number of documents using the word)) for two words in the 16 December 2008 minutes.
- **Sentiment scores:** I counted words from three short lists in the style of Loughran-McDonald (55 negative, 44 positive, 46 uncertainty words). For each meeting I computed net sentiment = (positive − negative) / total tokens, and uncertainty = uncertainty words / total tokens.
- **Time series:** I plotted both scores for every meeting with a 12-month rolling average, and marked four events: the Lehman Brothers failure (2008), the taper remarks (2013), the emergency COVID meeting (2020), and the first rate rise of 2022.
- **My own function:** I wrote `tfidf_score(word, doc, docs)`, which works out the TF-IDF score of any word in any document from the formula. It passed the lab's check.

## Key Findings

- **Dates dominate the TF-IDF matrix.** The terms with the highest average TF-IDF were *messrs* (0.0548), *july*, *loan*, *january*, *october*, *september*, *august*, *march*, *june* and *april*. Eight of the ten are month names, so the strongest signal is partly when a meeting happened, not what was said.
- **Common words score zero.** In the December 2008 minutes, *inflation* was used 28 times and *recession* only twice. But *inflation* appears in all 243 sets of minutes, so its IDF is ln(1) = 0 and its TF-IDF is 0. *Recession* scored 0.000443.
- **Sentiment:** Mean net sentiment was 0.007020 (standard deviation 0.008662), and mean uncertainty was 0.021718. The most negative meeting was 16 December 2008 (−0.0192), when the Fed cut rates to near zero. The most positive was 30 June 2004.
- **The financial crisis shows up clearly.** Yearly net sentiment was negative in 2008 (−0.0037) and 2009 (−0.0014), and 16 of the 25 meetings in those two years scored below zero.
- **Some results go against what I expected.** Uncertainty did not jump in 2013 (0.0220, close to the sample mean of 0.0217) or in 2020 (0.0181, below the mean). The highest-uncertainty meeting was 28 June 2007 (0.0392). Net sentiment stayed positive during the 2022 tightening (0.0059), because the lists count words like *growth* and *strong* as good news. A word-count dictionary measures words, not policy.
- **TF-IDF finds what a fixed list misses.** My function gave *coronavirus* a score of 0.01852 in the 15 March 2020 minutes and *tariff* 0.01205 in the 7 May 2025 minutes. Neither word is on the sentiment lists, so they could never have been flagged, but TF-IDF picks out any word that is unusually frequent in one meeting compared with the rest.

## Tools

Python, pandas, NumPy, NLTK, scikit-learn, Matplotlib, Google Colab
