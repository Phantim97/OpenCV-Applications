# OpenCV-Applications
Advanced OpenCV Applications

## Tests

```sh
cmake -S tests -B build-tests
cmake --build build-tests
ctest --test-dir build-tests --output-on-failure
```

The tests cover the MNIST header reader only; the rest needs OpenCV, dlib or libtorch.
