# gbdt

A small generic gradient-boosted regression model written in Rust.

## Usage

Provide one feature vector per training example and one target value per
example:

```rust
use gbdt::GradientBoosting;

fn main() -> Result<(), &'static str> {
    let features = vec![
        vec![500.0, 1.0],
        vec![1000.0, 2.0],
        vec![1500.0, 3.0],
        vec![2000.0, 4.0],
    ];
    let targets = [250.0, 500.0, 800.0, 1100.0];

    let mut model = GradientBoosting::<f64>::default();
    model.train(&features, &targets, 20)?;

    let prediction = model.predict(&[1250.0, 2.0])?;
    println!("Prediction: {prediction}");
    Ok(())
}
```

The feature order and meaning must remain consistent between training and
prediction. Training and prediction accept numeric inputs convertible to the
model's float type, including integer features and targets; predictions are
returned as that float type. The current model is in-memory only; saving and
loading trained models is not yet supported.

## Development

Run the test suite with `cargo test`. Check formatting with `cargo fmt -- --check`
and lint with `cargo clippy --all-targets -- -D warnings`.
