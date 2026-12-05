use num_traits::{Float, ToPrimitive};

struct Node<T = f64> {
    leaf: bool,
    feature: usize,
    threshold: T,
    value: T,

    left: Option<Box<Node<T>>>,
    right: Option<Box<Node<T>>>,
}

impl<T: Float> Default for Node<T> {
    fn default() -> Self {
        Self {
            leaf: true,
            feature: 0,
            threshold: T::zero(),
            value: T::zero(),
            left: None,
            right: None,
        }
    }
}

struct RegressionTree<T: Float = f64> {
    max_depth: usize,
    min_samples: usize,
    root: Option<Box<Node<T>>>,
}

pub struct GradientBoosting<T: Float = f64> {
    trees: Vec<RegressionTree<T>>,
    base_prediction: T,
    learning_rate: T,
}

impl<T: Float> Default for GradientBoosting<T> {
    fn default() -> Self {
        Self {
            base_prediction: T::zero(),
            learning_rate: T::from(0.1).expect("0.1 is representable as a float"),
            trees: Vec::new(),
        }
    }
}

impl<T: Float> GradientBoosting<T> {
    pub fn train<X: ToPrimitive + Copy, Y: ToPrimitive + Copy>(
        &mut self,
        x: &[Vec<X>],
        y: &[Y],
        number_of_trees: i32,
    ) -> Result<(), &'static str> {
        if x.is_empty() || x.len() != y.len() {
            return Err("invalid training data");
        }

        if number_of_trees <= 0 {
            return Err("number of trees must be positive");
        }

        let x: Vec<Vec<T>> = x
            .iter()
            .map(|row| {
                row.iter()
                    .map(|value| {
                        T::from(*value).ok_or("feature value cannot be represented as a float")
                    })
                    .collect()
            })
            .collect::<Result<_, _>>()?;
        let y: Vec<T> = y
            .iter()
            .map(|value| T::from(*value).ok_or("target value cannot be represented as a float"))
            .collect::<Result<_, _>>()?;

        self.train_float_values(&x, &y, number_of_trees)
    }

    fn train_float_values(
        &mut self,
        x: &[Vec<T>],
        y: &[T],
        number_of_trees: i32,
    ) -> Result<(), &'static str> {
        self.trees.clear();
        self.base_prediction = RegressionTree::<T>::mean(y);

        let mut predictions = vec![self.base_prediction; y.len()];

        for _ in 0..number_of_trees {
            let residuals: Vec<T> = y
                .iter()
                .zip(predictions.iter())
                .map(|(actual, predicted)| *actual - *predicted)
                .collect();

            let mut tree = RegressionTree::<T>::new();

            tree.train(x, &residuals)?;

            for (i, row) in x.iter().enumerate() {
                predictions[i] = predictions[i] + self.learning_rate * tree.predict(row)?;
            }

            self.trees.push(tree);
        }

        Ok(())
    }

    pub fn predict<X: ToPrimitive + Copy>(&self, x: &[X]) -> Result<T, &'static str> {
        let x: Vec<T> = x
            .iter()
            .map(|value| T::from(*value).ok_or("feature value cannot be represented as a float"))
            .collect::<Result<_, _>>()?;

        let mut prediction = self.base_prediction;

        for tree in &self.trees {
            prediction = prediction + self.learning_rate * tree.predict(&x)?;
        }

        Ok(prediction)
    }
}

impl<T: Float> RegressionTree<T> {
    fn new() -> Self {
        Self {
            max_depth: 3,
            min_samples: 2,
            root: None,
        }
    }

    fn mean(values: &[T]) -> T {
        if values.is_empty() {
            return T::zero();
        }

        values
            .iter()
            .copied()
            .fold(T::zero(), |sum, value| sum + value)
            / T::from(values.len()).expect("slice length is representable as a float")
    }

    #[cfg(test)]
    fn variance_error(values: &[T]) -> T {
        if values.is_empty() {
            return T::zero();
        }

        let avg = Self::mean(values);
        values.iter().copied().fold(T::zero(), |error, value| {
            let difference = value - avg;
            error + difference * difference
        })
    }

    pub fn train(&mut self, x: &[Vec<T>], y: &[T]) -> Result<(), &'static str> {
        if x.is_empty() || x.len() != y.len() {
            return Err("invalid training data");
        }

        self.root = Some(self.build(x, y, 0));
        Ok(())
    }

    fn predict_node(node: &Node<T>, x: &[T]) -> Result<T, &'static str> {
        if node.leaf {
            return Ok(node.value);
        }

        let feature_value = x
            .get(node.feature)
            .ok_or("feature vector has too few values")?;
        let child = if *feature_value <= node.threshold {
            node.left.as_deref()
        } else {
            node.right.as_deref()
        }
        .ok_or("tree node is missing a child")?;

        Self::predict_node(child, x)
    }

    pub fn predict(&self, x: &[T]) -> Result<T, &'static str> {
        let root = self.root.as_deref().ok_or("tree has not been trained")?;
        Self::predict_node(root, x)
    }

    pub fn build(&self, x: &[Vec<T>], y: &[T], depth: usize) -> Box<Node<T>> {
        let indices: Vec<usize> = (0..y.len()).collect();
        self.build_from_indices(x, y, &indices, depth)
    }

    fn build_from_indices(
        &self,
        x: &[Vec<T>],
        y: &[T],
        indices: &[usize],
        depth: usize,
    ) -> Box<Node<T>> {
        let mut node = Box::new(Node::default());

        node.value = indices
            .iter()
            .map(|&i| y[i])
            .fold(T::zero(), |sum, value| sum + value)
            / T::from(indices.len()).expect("slice length is representable as a float");

        if depth >= self.max_depth || indices.len() < self.min_samples * 2 {
            return node;
        }

        let mut best_feature: Option<usize> = None;
        let mut best_threshold = T::zero();

        let mut best_error = indices.iter().fold(T::zero(), |error, &i| {
            let difference = y[i] - node.value;
            error + difference * difference
        });

        if x.is_empty() {
            return node;
        }

        assert_eq!(x.len(), y.len(), "feature and target row counts must match");

        let features = x[0].len();
        assert!(
            x.iter().all(|row| row.len() == features),
            "all feature rows must have the same number of columns"
        );

        for (f, _) in x[0].iter().enumerate() {
            let mut sorted: Vec<(T, T)> = indices.iter().map(|&i| (x[i][f], y[i])).collect();
            sorted.sort_by(|a, b| match (a.0.is_nan(), b.0.is_nan()) {
                (true, true) => std::cmp::Ordering::Equal,
                (true, false) => std::cmp::Ordering::Greater,
                (false, true) => std::cmp::Ordering::Less,
                (false, false) => a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal),
            });

            let total_residual = sorted
                .iter()
                .fold(T::zero(), |sum, &(_, target)| sum + (target - node.value));
            let total_squared_residual = sorted.iter().fold(T::zero(), |sum, &(_, target)| {
                let residual = target - node.value;
                sum + residual * residual
            });
            let mut left_residual = T::zero();
            let mut left_squared_residual = T::zero();

            for split in 0..sorted.len().saturating_sub(1) {
                let residual = sorted[split].1 - node.value;
                left_residual = left_residual + residual;
                left_squared_residual = left_squared_residual + residual * residual;

                let left_count = split + 1;
                let right_count: usize = sorted.len() - left_count;
                if left_count < self.min_samples || right_count < self.min_samples {
                    continue;
                }

                let left_value = sorted[split].0;
                let right_value = sorted[split + 1].0;
                if left_value.is_nan() || right_value.is_nan() || left_value == right_value {
                    continue;
                }

                let left_count_float =
                    T::from(left_count).expect("slice length is representable as a float");
                let right_count_float =
                    T::from(right_count).expect("slice length is representable as a float");
                let right_residual = total_residual - left_residual;
                let right_squared_residual = total_squared_residual - left_squared_residual;
                let left_error = (left_squared_residual
                    - left_residual * left_residual / left_count_float)
                    .max(T::zero());
                let right_error = (right_squared_residual
                    - right_residual * right_residual / right_count_float)
                    .max(T::zero());
                let error = left_error + right_error;

                if error < best_error {
                    best_error = error;
                    best_feature = Some(f);
                    let two = T::from(2).expect("2 is representable as a float");
                    best_threshold = left_value / two + right_value / two;
                }
            }
        }

        let best_feature = match best_feature {
            Some(feature) => feature,
            None => return node,
        };

        let mut left_indices = Vec::with_capacity(indices.len());
        let mut right_indices = Vec::with_capacity(indices.len());

        for &i in indices {
            if x[i][best_feature] <= best_threshold {
                left_indices.push(i);
            } else {
                right_indices.push(i);
            }
        }

        node.leaf = false;
        node.feature = best_feature;
        node.threshold = best_threshold;

        node.left = Some(self.build_from_indices(x, y, &left_indices, depth + 1));
        node.right = Some(self.build_from_indices(x, y, &right_indices, depth + 1));

        node
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variance_error_returns_sum_of_squared_deviations() {
        assert_eq!(RegressionTree::variance_error(&[1.0_f64, 2.0, 3.0]), 2.0);
    }

    #[test]
    fn variance_error_is_zero_for_empty_values() {
        assert_eq!(RegressionTree::<f64>::variance_error(&[]), 0.0);
    }

    #[test]
    fn variance_error_supports_other_float_types() {
        assert_eq!(
            RegressionTree::<f32>::variance_error(&[1.0_f32, 2.0, 3.0]),
            2.0
        );
    }

    #[test]
    fn build_stores_the_mean_target_value() {
        let tree = RegressionTree::new();
        let node = tree.build(&[], &[1.0, 3.0], 0);

        assert_eq!(node.value, 2.0);
    }

    #[test]
    fn train_builds_a_tree_from_valid_data() {
        let x = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
        let y = [0.0, 0.0, 10.0, 10.0];
        let mut tree = RegressionTree::new();

        assert_eq!(tree.train(&x, &y), Ok(()));

        let root = tree.root.as_ref().expect("train should store the root");
        assert!(!root.leaf);
        assert_eq!(root.feature, 0);
        assert_eq!(root.threshold, 1.5);
        assert_eq!(root.left.as_ref().unwrap().value, 0.0);
        assert_eq!(root.right.as_ref().unwrap().value, 10.0);
    }

    #[test]
    fn train_rejects_empty_and_mismatched_data_without_replacing_the_tree() {
        let x = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
        let y = [0.0, 0.0, 10.0, 10.0];
        let mut tree = RegressionTree::new();

        tree.train(&x, &y).unwrap();
        let original_root = tree.root.as_ref().unwrap().threshold;

        assert_eq!(tree.train(&[], &[]), Err("invalid training data"));
        assert_eq!(tree.train(&x, &[0.0]), Err("invalid training data"));
        assert_eq!(tree.root.as_ref().unwrap().threshold, original_root);
    }

    #[test]
    fn predict_follows_the_tree_splits() {
        let x = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
        let y = [0.0, 0.0, 10.0, 10.0];
        let mut tree = RegressionTree::new();

        tree.train(&x, &y).unwrap();

        assert_eq!(tree.predict(&[1.0]), Ok(0.0));
        assert_eq!(tree.predict(&[2.0]), Ok(10.0));
    }

    #[test]
    fn predict_reports_untrained_trees_and_short_feature_vectors() {
        let mut tree = RegressionTree::new();
        assert_eq!(tree.predict(&[0.0]), Err("tree has not been trained"));

        let x = vec![
            vec![0.0, 0.0],
            vec![0.0, 1.0],
            vec![0.0, 2.0],
            vec![0.0, 3.0],
        ];
        let y = [0.0, 0.0, 10.0, 10.0];
        tree.train(&x, &y).unwrap();

        assert_eq!(
            tree.predict(&[0.0]),
            Err("feature vector has too few values")
        );
    }

    #[test]
    fn gradient_boosting_train_fits_sequential_residuals() {
        let x = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
        let y = [1.0, 1.0, 3.0, 3.0];
        let mut model = GradientBoosting::<f64>::default();

        model.train(&x, &y, 2).unwrap();

        assert_eq!(model.base_prediction, 2.0);
        assert_eq!(model.trees.len(), 2);
        assert_eq!(model.trees[0].predict(&[0.0]), Ok(-1.0));
        assert_eq!(model.trees[0].predict(&[3.0]), Ok(1.0));
        assert!((model.trees[1].predict(&[0.0]).unwrap() + 0.9).abs() < 1e-12);
        assert!((model.trees[1].predict(&[3.0]).unwrap() - 0.9).abs() < 1e-12);
    }

    #[test]
    fn gradient_boosting_train_and_predict_support_f32() {
        let x = vec![vec![0.0_f32], vec![1.0], vec![2.0], vec![3.0]];
        let y = [1.0_f32, 1.0, 3.0, 3.0];
        let mut model = GradientBoosting::<f32>::default();

        model.train(&x, &y, 2).unwrap();

        assert_eq!(model.base_prediction, 2.0);
        assert!((model.predict(&[0.0]).unwrap() - 1.81).abs() < 1e-5);
        assert!((model.predict(&[3.0]).unwrap() - 2.19).abs() < 1e-5);
    }

    #[test]
    fn gradient_boosting_train_rejects_invalid_inputs_without_replacing_model() {
        let x = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
        let y = [1.0, 1.0, 3.0, 3.0];
        let mut model = GradientBoosting::<f64>::default();
        model.train(&x, &y, 1).unwrap();

        assert_eq!(
            model.train(&[] as &[Vec<f64>], &[] as &[f64], 1),
            Err("invalid training data")
        );
        assert_eq!(model.train(&x[..3], &y, 1), Err("invalid training data"));
        assert_eq!(
            model.train(&x, &y, 0),
            Err("number of trees must be positive")
        );
        assert_eq!(
            model.train(&x, &y, -1),
            Err("number of trees must be positive")
        );
        assert_eq!(model.trees.len(), 1);
        assert_eq!(model.base_prediction, 2.0);
    }

    #[test]
    fn gradient_boosting_accepts_integer_energy_data() {
        let x = vec![
            vec![500, 1],
            vec![750, 1],
            vec![1000, 2],
            vec![1250, 2],
            vec![1500, 3],
            vec![1750, 4],
        ];
        let y = [250, 350, 500, 700, 850, 1050];
        let mut model = GradientBoosting::<f64>::default();

        model.train(&x, &y, 20).unwrap();

        let small_home_usage = model.predict(&[600, 1]).unwrap();
        let large_home_usage = model.predict(&[1600, 3]).unwrap();

        assert!(small_home_usage.is_finite());
        assert!(large_home_usage.is_finite());
        assert!(small_home_usage < large_home_usage);
    }

    #[test]
    fn gradient_boosting_accepts_float_energy_data() {
        let x = vec![
            vec![500.0, 1.0],
            vec![750.0, 1.0],
            vec![1000.0, 2.0],
            vec![1250.0, 2.0],
            vec![1500.0, 3.0],
            vec![1750.0, 4.0],
        ];
        let y = [250.0, 350.0, 500.0, 700.0, 850.0, 1050.0];
        let mut model = GradientBoosting::<f64>::default();

        model.train(&x, &y, 20).unwrap();

        let small_home_usage = model.predict(&[600.0, 1.0]).unwrap();
        let large_home_usage = model.predict(&[1600.0, 3.0]).unwrap();

        assert!(small_home_usage.is_finite());
        assert!(large_home_usage.is_finite());
        assert!(small_home_usage < large_home_usage);
    }
}
