/** Original glossary text. No figures here: numbers come from the engine elsewhere. */
export interface Term {
  term: string;
  def: string;
}

export const GLOSSARY: Term[] = [
  {
    term: 'Basic strategy',
    def: 'The best play for every hand using only your cards and the dealer upcard, for a given set of rules.',
  },
  {
    term: 'Bankroll',
    def: 'Money set aside only for play. In this app it is always practice chips.',
  },
  { term: 'Bet ramp', def: 'A table saying how many units to bet at each true count.' },
  { term: 'Bet spread', def: 'Ratio of the largest bet to the smallest, for example 1 to 12.' },
  { term: 'Burn card', def: 'A card discarded unseen after the shuffle.' },
  { term: 'Bust', def: 'A hand over 21. A player who busts loses even if the dealer busts later.' },
  {
    term: 'Composition-dependent strategy',
    def: 'Strategy that looks at the exact cards in your hand, not just the total. The charts here are computed this way and averaged per cell.',
  },
  {
    term: 'CSM',
    def: 'Continuous shuffling machine. Cards go back after each round, so a count never builds.',
  },
  {
    term: 'Cut card',
    def: 'Plastic card placed in the shoe; when it comes out, the shoe is shuffled after the round.',
  },
  { term: 'DAS', def: 'Double after split allowed.' },
  {
    term: 'Deviation / index play',
    def: 'Playing differently from basic strategy because the true count is at or past a threshold (the index).',
  },
  {
    term: 'ENHC',
    def: 'European no hole card. The dealer takes the second card after players act; a dealer blackjack takes doubled and split bets too.',
  },
  {
    term: 'Expected value (EV)',
    def: 'The average result of a decision over the long run, as a fraction of the bet.',
  },
  { term: 'Fab 4', def: 'Four surrender index plays used alongside the Illustrious 18.' },
  { term: 'H17 / S17', def: 'Dealer hits / stands on soft 17.' },
  { term: 'Hard hand', def: 'A hand with no ace, or with every ace counted as 1.' },
  { term: 'Hi-Lo', def: 'A counting system: 2–6 count +1, 7–9 count 0, tens and aces count −1.' },
  { term: 'House edge', def: 'The average fraction of each bet the casino expects to win.' },
  { term: 'Illustrious 18', def: 'A widely taught set of the index plays that matter most.' },
  {
    term: 'Insurance',
    def: 'Side bet that the dealer has blackjack when showing an ace. Pays 2:1. Basic strategy never takes it; a counter takes it at high counts.',
  },
  {
    term: 'Kelly criterion',
    def: 'Betting a fraction of bankroll equal to edge divided by variance, which maximises long-run growth. Usually scaled down.',
  },
  {
    term: 'n0 (N-zero)',
    def: 'Hands needed before the expected result equals one standard deviation of luck.',
  },
  {
    term: 'Peek',
    def: 'The dealer checks for blackjack with an ace or ten up before players act.',
  },
  { term: 'Penetration', def: 'Fraction of the shoe dealt before the shuffle.' },
  {
    term: 'Practice chips',
    def: 'The play money used in this app. They have no value and cannot be bought or cashed out.',
  },
  { term: 'Risk of ruin', def: 'Chance of losing the whole bankroll before the edge shows.' },
  { term: 'Running count', def: 'Sum of the tags of every card seen since the shuffle.' },
  { term: 'Shoe', def: 'Box holding several shuffled decks.' },
  { term: 'Soft hand', def: 'A hand with an ace counted as 11.' },
  { term: 'Split', def: 'Turn a pair into two hands, each with its own bet.' },
  {
    term: 'Standard deviation',
    def: 'Typical size of the swing around the average. In blackjack it is large compared with the edge.',
  },
  {
    term: 'Surrender',
    def: 'Give up half the bet and end the hand. Late surrender is offered only after the dealer checks for blackjack.',
  },
  {
    term: 'True count',
    def: 'Running count divided by decks remaining. It measures how rich the rest of the shoe is in tens and aces.',
  },
  { term: 'Unit', def: 'The base bet size, usually the table minimum.' },
  { term: 'Variance', def: 'Square of the standard deviation. Used in Kelly and risk of ruin.' },
];
