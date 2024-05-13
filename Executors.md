## Preview
Executors are useful for speeding up computations by parallelizing tasks. In EC-KitY, executors are used for concurrent fitness evaluation.
Currently, we support `ThreadPoolExecutor` and `ProcessPoolExecutor`.
The documentation of Executors is available [here](https://docs.python.org/3/library/concurrent.futures.html).

## Process Pool Executor
This executor computes fitness scores by creating multiple processes that can run on different CPUs in parallel. Note that this adds a slight overhead in runtime since process creation and inter-process communication is costly. Thus, this executor should be used for heavier fitness functions.


## Thread Pool Executor
This executor creates several threads for fitness computation. Due to Python's GIL (Global Interpreter Lock), only a single thread can be executed at a time.
GIL is released by performing I/O operations (opening a file, reading from a socket, etc.), or by invoking  C functions such as in `NumPy`([NumPy vs GIL reference](https://superfastpython.com/numpy-vs-gil/)).
This executor should be used if your fitness function releases the GIL frequently.

## Max Workers
The value of `max_workers` dictates the number of worker processes/threads created. Passing `None` will automatically assign the maximum possible number (similarly to `n_jobs=-1` in `joblib`). In contrast, passing 1 will not create additional processes/threads. This is useful for cases where the fitness function is computed quickly and takes less time than the overhead of using additional processes/threads.

## Usage
Setting the desired Executor is done by passing the (optional) arguments `executor` and `max_workers` to the constructor of `SimpleEvolution`, as follows:
```python
algo = SimpleEvolution(
    # ...
    executor="process",  # or "thread"
    max_workers=3,
    # ...
)
```