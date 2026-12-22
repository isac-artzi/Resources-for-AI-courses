# Make Connect Four fast enough

A helper for Product 5 (Search Arena), AIT-206 Topic 5.

A tournament with 200 games per pairing is a lot of thinking. Usually the board is slow, not the algorithm.

## 1. Measure before you optimize

```bash
python -m cProfile -s cumtime your_tournament.py
```

Scroll up and read the first five lines of the table. Usually the slow part is the function that looks for four in a row.

## 2. Use a board made of bits

`juno_kit.py` stores a position as two whole numbers, one per player. Every disc is one bit. Then four in a row in one direction is two lines:

```python
y = x & (x >> d)            # pairs of neighbors
four = y & (y >> 2 * d)     # pairs of pairs
```

Use d = 1 (vertical), 7 (horizontal), 6 and 8 (diagonals). Time it against your own loop.

## 3. Do not think twice

Different move orders lead to the same position. Store known results in a dictionary, with the position as the key. This is called a **transposition table**.

## 4. Budgets, not hope

The service must never think forever. Count the positions and stop:

```python
if budget["left"] <= 0:
    return evaluate(board)
budget["left"] -= 1
```

Return the budget that was used in the response. The assignment asks for it, and there is a test for it.

## 5. Run the tournament outside the app

Play the games on your laptop, write them to the games table, and let the app only **read** the results. Give every game a seed, so that the original and the revised agent meet the same games.

## 6. Several processors

```python
from multiprocessing import Pool

if __name__ == "__main__":
    with Pool() as pool:
        rows = pool.starmap(play_one_game, jobs)
```

Give every job its own random generator, for example `np.random.default_rng(job_number)`. Otherwise all processes may play the same game. Keep the `if __name__` line: Windows and Mac need it.

## Check yourself

Why should both agents get the same number of positions, and not the same depth?

(Answer: a fair race needs the same clock, as in Week 8.)
