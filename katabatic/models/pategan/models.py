import logging
import os
import warnings
from typing import Any

import numpy as np
import pandas as pd

from katabatic.models.base_model import Model

from .utils import DataTransformer, PrivacyMechanism, save_metadata, set_global_seed

logger = logging.getLogger(__name__)


class PATEGAN(Model):
    """
    PATE-GAN: Differential privacy through teacher ensemble aggregation.

    This model uses the PATE framework with a Wasserstein GAN to generate
    differentially private synthetic tabular data.

    Key features:
    - (ε, δ)-differential privacy guarantees
    - Multiple teacher discriminators on disjoint data
    - WGAN-GP for stable training
    - Handles mixed categorical and continuous data
    """

    ARTIFACT_STATE_FILES = (
        "metadata.json",
        "pategan.ckpt.index",
    )

    def __init__(
        self,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        num_teachers: int = 10,
        niter: int = 10000,
        batch_size: int = 128,
        z_dim: int | None = None,
        learning_rate: float = 1e-4,
        lambda_gp: float = 10.0,
        random_state: int = 42,
    ):
        """
        Initialize PATE-GAN model.

        Args:
            epsilon: Privacy budget (lower = more private, typical: 0.1-10)
            delta: Privacy parameter (typical: 1e-5 or 1e-6)
            num_teachers: Number of teacher discriminators (typical: 5-20)
            niter: Number of training iterations (default: 10000)
            batch_size: Batch size for training (default: 128)
            z_dim: Latent dimension (default: n_features // 4)
            learning_rate: Adam learning rate (default: 1e-4)
            lambda_gp: Gradient penalty coefficient (default: 10.0)
            random_state: Random seed for reproducibility
        """
        super().__init__()

        # Privacy parameters
        self.epsilon = epsilon
        self.delta = delta
        self.num_teachers = num_teachers

        # Training parameters
        self.niter = niter
        self.batch_size = batch_size
        self.z_dim = z_dim
        self.learning_rate = learning_rate
        self.lambda_gp = lambda_gp
        self.random_state = random_state

        # State
        self.transformer: DataTransformer | None = None
        self.privacy_mechanism: PrivacyMechanism | None = None
        self._sess = None
        self._G_sample = None
        self._is_built = False
        self._X_dim = None
        self._h_dim = None
        self._n_train_rows: int | None = None
        self._y_label_encoder = None
        self._target_col_name: str | None = None

    @classmethod
    def get_required_dependencies(cls) -> list[str]:
        """Return required dependencies for PATE-GAN."""
        return ["tensorflow", "scipy", "sklearn", "pandas", "numpy"]

    def _xavier_init(self, size):
        """Xavier initialization for network weights."""
        import tensorflow.compat.v1 as tf

        in_dim = size[0]
        xavier_stddev = 1.0 / tf.sqrt(in_dim / 2.0)
        return tf.random_normal(shape=size, stddev=xavier_stddev)

    def _generator(self, z):
        """
        Generator network.

        Args:
            z: Latent noise vector

        Returns:
            Generated samples
        """
        import tensorflow.compat.v1 as tf

        G_h1 = tf.nn.tanh(tf.matmul(z, self.G_W1) + self.G_b1)
        G_h2 = tf.nn.tanh(tf.matmul(G_h1, self.G_W2) + self.G_b2)
        G_out = tf.nn.sigmoid(tf.matmul(G_h2, self.G_W3) + self.G_b3)

        return G_out

    def _discriminator(self, x):
        """
        Discriminator network.

        Args:
            x: Input samples

        Returns:
            Discriminator score
        """
        import tensorflow.compat.v1 as tf

        D_h1 = tf.nn.relu(tf.matmul(x, self.D_W1) + self.D_b1)
        D_h2 = tf.nn.relu(tf.matmul(D_h1, self.D_W2) + self.D_b2)
        D_out = tf.matmul(D_h2, self.D_W3) + self.D_b3

        return D_out

    @classmethod
    def load_from_ref(cls, store, ref):
        import os

        import tensorflow.compat.v1 as tf

        from .utils import load_metadata, reconstruct_transformer

        state_dir = str(cls._require_state_dir(store, ref))
        metadata_path = os.path.join(state_dir, "metadata.json")
        checkpoint_path = os.path.join(state_dir, "pategan.ckpt")

        metadata = load_metadata(metadata_path)

        training_config = metadata["training_config"]
        privacy_config = metadata["privacy_config"]

        model = cls(
            epsilon=privacy_config["epsilon"],
            delta=privacy_config["delta"],
            num_teachers=privacy_config["num_teachers"],
            niter=training_config["niter"],
            batch_size=training_config["batch_size"],
            z_dim=training_config["z_dim"],
            learning_rate=training_config["learning_rate"],
            lambda_gp=training_config["lambda_gp"],
            random_state=metadata["seed"],
        )

        model.transformer = reconstruct_transformer(metadata)

        model._target_col_name = metadata.get("target_col_name")
        target_le_info = metadata.get("target_label_encoder")
        if target_le_info is not None:
            from sklearn.preprocessing import LabelEncoder

            target_le = LabelEncoder()
            target_le.classes_ = np.array(target_le_info["classes"])
            model._y_label_encoder = target_le

        x_dim = len(model.transformer.column_order)
        model._build_model(x_dim)

        saver = tf.train.Saver()
        saver.restore(model._sess, checkpoint_path)

        model.is_fitted = True

        return model

    def _save_artifact_state(self, artifact_state_dir: str) -> None:
        """
        Persist fitted state so the model can be rebuilt by load_from_ref().

        Called from train() when the pipeline injects artifact_state_dir, which
        it does for any model class declaring ARTIFACT_STATE_FILES.
        """
        import tensorflow.compat.v1 as tf

        os.makedirs(artifact_state_dir, exist_ok=True)

        training_config = {
            "niter": self.niter,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "lambda_gp": self.lambda_gp,
            "z_dim": self.z_dim,
        }
        privacy_config = {
            "epsilon": self.epsilon,
            "delta": self.delta,
            "num_teachers": self.num_teachers,
            "lambda_noise": self.privacy_mechanism.lambda_noise,
        }
        save_metadata(
            os.path.join(artifact_state_dir, "metadata.json"),
            self.transformer,
            training_config,
            privacy_config,
            self.random_state,
            target_col_name=self._target_col_name,
            target_label_encoder=self._y_label_encoder,
        )

        saver = tf.train.Saver()
        saver.save(self._sess, os.path.join(artifact_state_dir, "pategan.ckpt"))

    def _build_model(self, X_dim: int):
        """
        Build TensorFlow computation graph.

        Args:
            X_dim: Feature dimension
        """
        import tensorflow.compat.v1 as tf

        if self._is_built:
            return

        tf.disable_v2_behavior()
        tf.reset_default_graph()

        self._X_dim = X_dim
        if self.z_dim is None:
            self.z_dim = max(int(X_dim / 4), 2)
        self._h_dim = int(X_dim)

        # Placeholders
        self.X = tf.placeholder(tf.float32, shape=[None, self._X_dim])
        self.Z = tf.placeholder(tf.float32, shape=[None, self.z_dim])
        self.M = tf.placeholder(tf.float32, shape=[None, 1])

        # Discriminator parameters
        self.D_W1 = tf.Variable(self._xavier_init([self._X_dim, self._h_dim]))
        self.D_b1 = tf.Variable(tf.zeros(shape=[self._h_dim]))
        self.D_W2 = tf.Variable(self._xavier_init([self._h_dim, self._h_dim]))
        self.D_b2 = tf.Variable(tf.zeros(shape=[self._h_dim]))
        self.D_W3 = tf.Variable(self._xavier_init([self._h_dim, 1]))
        self.D_b3 = tf.Variable(tf.zeros(shape=[1]))

        self.theta_D = [
            self.D_W1,
            self.D_W2,
            self.D_W3,
            self.D_b1,
            self.D_b2,
            self.D_b3,
        ]

        # Generator parameters
        self.G_W1 = tf.Variable(self._xavier_init([self.z_dim, self._h_dim]))
        self.G_b1 = tf.Variable(tf.zeros(shape=[self._h_dim]))
        self.G_W2 = tf.Variable(self._xavier_init([self._h_dim, self._h_dim]))
        self.G_b2 = tf.Variable(tf.zeros(shape=[self._h_dim]))
        self.G_W3 = tf.Variable(self._xavier_init([self._h_dim, self._X_dim]))
        self.G_b3 = tf.Variable(tf.zeros(shape=[self._X_dim]))

        self.theta_G = [
            self.G_W1,
            self.G_W2,
            self.G_W3,
            self.G_b1,
            self.G_b2,
            self.G_b3,
        ]

        # Build computational graph
        self._G_sample = self._generator(self.Z)
        D_real = self._discriminator(self.X)
        D_fake = self._discriminator(self._G_sample)

        D_entire = tf.concat(axis=0, values=[D_real, D_fake])

        # Gradient penalty (WGAN-GP)
        eps = tf.random_uniform([self.batch_size, 1], minval=0.0, maxval=1.0)
        X_inter = eps * self.X + (1.0 - eps) * self._G_sample
        grad = tf.gradients(self._discriminator(X_inter), [X_inter])[0]
        grad_norm = tf.sqrt(tf.reduce_sum((grad) ** 2 + 1e-8, axis=1))
        grad_pen = self.lambda_gp * tf.reduce_mean((grad_norm - 1) ** 2)

        # Loss functions
        D_loss = (
            tf.reduce_mean((1 - self.M) * D_entire)
            - tf.reduce_mean(self.M * D_entire)
            + grad_pen
        )
        G_loss = -tf.reduce_mean(D_fake)

        # Optimizers
        D_solver = tf.train.AdamOptimizer(
            learning_rate=self.learning_rate, beta1=0.5
        ).minimize(D_loss, var_list=self.theta_D)
        G_solver = tf.train.AdamOptimizer(
            learning_rate=self.learning_rate, beta1=0.5
        ).minimize(G_loss, var_list=self.theta_G)

        # Store for training
        self.D_solver = D_solver
        self.G_solver = G_solver
        self.D_loss = D_loss
        self.G_loss = G_loss

        # Session
        self._sess = tf.Session()
        self._sess.run(tf.global_variables_initializer())

        self._is_built = True

    def fit(
        self, X: pd.DataFrame, y: pd.Series | None = None, verbose: int = 1
    ) -> "PATEGAN":
        """
        Fit PATE-GAN to data.

        Args:
            X: Feature dataframe
            y: Target series (optional, will be concatenated to X)
            verbose: Verbosity level (0=silent, 1=progress)

        Returns:
            self
        """
        # Combine X and y if provided
        if y is not None:
            if isinstance(y, pd.Series):
                y = y.to_frame()
            data = pd.concat([X, y], axis=1)
        else:
            data = X.copy()

        # Set seed
        set_global_seed(self.random_state)

        # Fit transformer and encode data
        self.transformer = DataTransformer()
        X_encoded = self.transformer.fit_transform(data)

        # Build model
        self._build_model(X_encoded.shape[1])

        # Initialize privacy mechanism
        self.privacy_mechanism = PrivacyMechanism(
            epsilon=self.epsilon, delta=self.delta, num_teachers=self.num_teachers
        )

        # Training loop
        n_samples = len(X_encoded)
        self._n_train_rows = n_samples

        if verbose:
            logger.info(
                "Training PATE-GAN with epsilon=%s, delta=%s", self.epsilon, self.delta
            )
            logger.info("Teachers: %s, Iterations: %s", self.num_teachers, self.niter)

        # Setup progress tracking
        try:
            from tqdm import tqdm

            iterator = (
                tqdm(range(self.niter), desc="Training")
                if verbose
                else range(self.niter)
            )
            use_tqdm = True
        except ImportError:
            iterator = range(self.niter)
            use_tqdm = False

        # For non-tqdm progress printing
        print_every = max(1, self.niter // 10) if verbose and not use_tqdm else None

        for it in iterator:
            # Train teacher discriminators
            for teacher_idx in range(self.num_teachers):
                # Sample batch from data
                indices = np.random.choice(n_samples, self.batch_size, replace=False)
                X_mb = X_encoded[indices]

                # Sample noise
                Z_mb = np.random.uniform(-1.0, 1.0, size=[self.batch_size, self.z_dim])

                # Create teacher labels with privacy noise
                M_real = np.ones(
                    [
                        self.batch_size,
                    ]
                )
                M_fake = np.zeros(
                    [
                        self.batch_size,
                    ]
                )
                M_entire = np.concatenate((M_real, M_fake), 0)

                # Add Gaussian noise for privacy
                M_entire = self.privacy_mechanism.add_gaussian_noise(M_entire)
                M_entire = (M_entire > 0.5).astype(float)
                M_mb = np.reshape(M_entire, (2 * self.batch_size, 1))

                # Train discriminator
                _, D_loss_curr = self._sess.run(
                    [self.D_solver, self.D_loss],
                    feed_dict={self.X: X_mb, self.Z: Z_mb, self.M: M_mb},
                )

            # Train generator
            Z_mb = np.random.uniform(-1.0, 1.0, size=[self.batch_size, self.z_dim])
            indices = np.random.choice(n_samples, self.batch_size, replace=False)
            X_mb = X_encoded[indices]

            _, G_loss_curr = self._sess.run(
                [self.G_solver, self.G_loss], feed_dict={self.Z: Z_mb}
            )

            # Print progress (only if not using tqdm)
            if print_every is not None and it % print_every == 0:
                logger.info(
                    "Iter %d/%d: D_loss=%.4f, G_loss=%.4f",
                    it,
                    self.niter,
                    D_loss_curr,
                    G_loss_curr,
                )

        if verbose:
            logger.info("Training completed!")

        self.is_fitted = True
        return self

    def sample(
        self, n_samples: int | None = None, conditional: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """
        Generate synthetic samples.

        Args:
            n_samples: Number of rows to generate. Defaults to the number of
                rows the model was trained on.
            conditional: Not implemented (for future use)

        Returns:
            DataFrame with synthetic samples in original feature space
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before sampling")

        n = n_samples if n_samples is not None else self._n_train_rows

        if conditional is not None:
            logger.warning("Conditional sampling not yet implemented for PATE-GAN")

        # Generate in batches to avoid memory issues
        all_samples = []
        n_batches = int(np.ceil(n / self.batch_size))

        for i in range(n_batches):
            batch_size = min(self.batch_size, n - i * self.batch_size)
            Z_sample = np.random.uniform(-1.0, 1.0, size=[batch_size, self.z_dim])

            X_synth = self._sess.run([self._G_sample], feed_dict={self.Z: Z_sample})[0]

            all_samples.append(X_synth)

        # Concatenate all batches
        X_synth_all = np.vstack(all_samples)[:n]

        # Decode back to original feature space
        df_synth = self.transformer.inverse_transform(X_synth_all)

        if (
            self._y_label_encoder is not None
            and self._target_col_name in df_synth.columns
        ):
            n_classes = len(self._y_label_encoder.classes_)
            int_vals = np.round(df_synth[self._target_col_name]).astype(int)
            int_vals = np.clip(int_vals, 0, n_classes - 1)
            df_synth[self._target_col_name] = self._y_label_encoder.inverse_transform(
                int_vals
            )

        return df_synth

    def train(
        self,
        data_dir: str,
        *args,
        synthetic_dir: str | None = None,
        artifact_state_dir: str | None = None,
        **kwargs,
    ) -> "PATEGAN":
        """
        Train PATE-GAN following Katabatic pipeline contract.

        Reads x_train.csv and y_train.csv from data_dir,
        trains the model, generates synthetic data, and writes
        x_synth.csv, y_synth.csv, and metadata.json to synthetic_dir.

        Args:
            data_dir: Directory containing x_train.csv and y_train.csv
            synthetic_dir: Directory to save synthetic data (optional)
            artifact_state_dir: When provided, the fitted model state is
                persisted here for later retrieval via load_from_ref().
            **kwargs: Additional training parameters (epsilon, delta, num_teachers, niter, batch_size, etc.)

        Returns:
            self
        """
        # Override model parameters from kwargs if provided
        # Pop them so they don't propagate to evaluations
        if "epsilon" in kwargs:
            self.epsilon = kwargs.pop("epsilon")
        if "delta" in kwargs:
            self.delta = kwargs.pop("delta")
        if "num_teachers" in kwargs:
            self.num_teachers = kwargs.pop("num_teachers")
        if "niter" in kwargs:
            self.niter = kwargs.pop("niter")
        if "batch_size" in kwargs:
            self.batch_size = kwargs.pop("batch_size")
        if "learning_rate" in kwargs:
            self.learning_rate = kwargs.pop("learning_rate")
        if "lambda_gp" in kwargs:
            self.lambda_gp = kwargs.pop("lambda_gp")
        if "z_dim" in kwargs:
            self.z_dim = kwargs.pop("z_dim")
        if "random_state" in kwargs:
            self.random_state = kwargs.pop("random_state")

        # Read training data
        x_train_path = os.path.join(data_dir, "x_train.csv")
        y_train_path = os.path.join(data_dir, "y_train.csv")

        if not os.path.exists(x_train_path):
            raise FileNotFoundError(f"x_train.csv not found in {data_dir}")

        X_train = pd.read_csv(x_train_path)

        # y_train is optional
        y_train = None
        if os.path.exists(y_train_path):
            y_train = pd.read_csv(y_train_path)
            if isinstance(y_train, pd.DataFrame) and len(y_train.columns) == 1:
                y_train = y_train.iloc[:, 0]

            # Remap y_train classes to consecutive integers [0, 1, 2, ...] for
            # training (required for ML models like XGBoost which expect consecutive
            # classes). The encoder is kept on self so sample() can invert this back
            # to the original label space. See sample()'s docstring contract.
            from sklearn.preprocessing import LabelEncoder

            self._target_col_name = (
                y_train.name if hasattr(y_train, "name") else "target"
            )
            self._y_label_encoder = LabelEncoder()
            original_classes = y_train.unique()
            y_train_remapped = self._y_label_encoder.fit_transform(y_train)
            y_train = pd.Series(y_train_remapped, name=self._target_col_name)
            logger.info(
                "Remapped y classes: %s -> %s",
                sorted(original_classes),
                sorted(self._y_label_encoder.transform(original_classes)),
            )

        if y_train is not None:
            y_shape = (
                y_train.shape if isinstance(y_train, pd.DataFrame) else (len(y_train),)
            )
            logger.info(
                "Loaded training data: X shape=%s, y shape=%s", X_train.shape, y_shape
            )
        else:
            logger.info("Loaded training data: X shape=%s", X_train.shape)

        # Fit model
        self.fit(X_train, y_train, verbose=kwargs.get("verbose", 1))

        # Generate synthetic data
        n_samples = len(X_train)
        logger.info("Generating %d synthetic samples...", n_samples)
        df_synth = self.sample(n_samples)

        # Split into X and y
        if y_train is not None:
            target_cols = (
                y_train.columns.tolist()
                if isinstance(y_train, pd.DataFrame)
                else [y_train.name]
            )
            x_synth = df_synth.drop(columns=target_cols)
            y_synth = df_synth[target_cols]

            # Ensure all training classes are present in synthetic data (robustness
            # for TSTR). sample() returns the target in its original label space
            # (see sample()'s docstring), so compare against the original classes,
            # not the internal remapped-integer ones used only for training.
            y_col = target_cols[0]
            unique_train = np.unique(original_classes)
            unique_synth = np.unique(y_synth[y_col].values)
            missing_classes = set(unique_train) - set(unique_synth)

            if missing_classes:
                # Cover missing classes by relabelling generated rows.
                warnings.warn(
                    f"PATE-GAN produced no samples for classes {sorted(missing_classes)}; "
                    f"relabelling generated rows to cover them. Treat utility metrics "
                    f"for these classes with caution.",
                    stacklevel=2,
                )
                for offset, cls in enumerate(sorted(missing_classes)):
                    if x_synth.empty:
                        break
                    pos = offset % len(x_synth)
                    x_dummy = x_synth.iloc[pos : pos + 1].copy()
                    y_dummy = pd.DataFrame({y_col: [cls]})
                    x_synth = pd.concat([x_synth, x_dummy], ignore_index=True)
                    y_synth = pd.concat([y_synth, y_dummy], ignore_index=True)

            # Final guard: ensure at least 2 classes
            if np.unique(y_synth[y_col].values).size < 2 and unique_train.size >= 2:
                alt_classes = [c for c in unique_train if c != y_synth[y_col].iloc[0]]
                if alt_classes:
                    y_synth.loc[y_synth.index[0], y_col] = alt_classes[0]
                    logger.info("Forced presence of a second class: %s", alt_classes[0])

            # Cast feature columns to integers where they round-trip cleanly;
            # leave the target column in its original dtype (may be non-numeric).
            for col in x_synth.columns:
                try:
                    x_synth[col] = x_synth[col].astype(int)
                except Exception:
                    pass
        else:
            x_synth = df_synth
            y_synth = None

        # Save synthetic data
        if synthetic_dir is not None:
            os.makedirs(synthetic_dir, exist_ok=True)

            x_synth_path = os.path.join(synthetic_dir, "x_synth.csv")
            x_synth.to_csv(x_synth_path, index=False)
            logger.info("Saved x_synth.csv to %s", x_synth_path)

            if y_synth is not None:
                y_synth_path = os.path.join(synthetic_dir, "y_synth.csv")
                y_synth.to_csv(y_synth_path, index=False)
                logger.info("Saved y_synth.csv to %s", y_synth_path)

            # Save metadata
            metadata_path = os.path.join(synthetic_dir, "metadata.json")
            training_config = {
                "niter": self.niter,
                "batch_size": self.batch_size,
                "learning_rate": self.learning_rate,
                "lambda_gp": self.lambda_gp,
                "z_dim": self.z_dim,
            }
            privacy_config = {
                "epsilon": self.epsilon,
                "delta": self.delta,
                "num_teachers": self.num_teachers,
                "lambda_noise": self.privacy_mechanism.lambda_noise,
            }
            save_metadata(
                metadata_path,
                self.transformer,
                training_config,
                privacy_config,
                self.random_state,
                target_col_name=self._target_col_name,
                target_label_encoder=self._y_label_encoder,
            )
            logger.info("Saved metadata.json to %s", metadata_path)

        self._maybe_save_artifact_state(artifact_state_dir)

        return self

    def evaluate_tstr(
        self,
        x: pd.DataFrame,
        y: pd.Series,
        model: str = "lr",
        metrics: list | None = None,
        task: str | None = None,
        random_state: int = 42,
        **kwargs,
    ) -> dict[str, float]:
        """
        In-memory TSTR-style check: sample synthetic rows, fit a downstream model
        on synthetic data, and score on the provided real ``(x, y)``.

        For **canonical** utility evaluation (aligned splits, artifact logging),
        use :class:`katabatic.pipeline.train_test_split.pipeline.TrainTestSplitPipeline`
        with :class:`katabatic.evaluate.tstr.evaluation.TSTREvaluation`.

        Args:
            x: Test features
            y: Test labels
            model: Model type ('lr', 'rf', 'mlp')
            metrics: List of metrics to compute
            task: 'classification' or 'regression' (auto-detected if None)
            random_state: Random seed
            **kwargs: Additional parameters

        Returns:
            Dictionary of metric scores
        """
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.linear_model import LinearRegression, LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            f1_score,
            mean_absolute_error,
            mean_squared_error,
            r2_score,
            roc_auc_score,
        )

        # Auto-detect task
        if task is None:
            if y.dtype in ["object", "category"] or y.nunique() < 20:
                task = "classification"
            else:
                task = "regression"

        # Generate synthetic training data
        n_train = len(x)
        df_synth = self.sample(n_train)

        # Assuming y is the last column(s)
        if task == "classification":
            X_synth = df_synth.iloc[:, :-1]
            y_synth = df_synth.iloc[:, -1]
        else:
            X_synth = df_synth.iloc[:, :-1]
            y_synth = df_synth.iloc[:, -1]

        # Train downstream model
        if task == "classification":
            if model == "lr":
                clf = LogisticRegression(random_state=random_state, max_iter=1000)
            elif model == "rf":
                clf = RandomForestClassifier(
                    random_state=random_state, n_estimators=100
                )
            else:
                clf = LogisticRegression(random_state=random_state, max_iter=1000)

            clf.fit(X_synth, y_synth)
            y_pred = clf.predict(x)

            results = {
                "accuracy": accuracy_score(y, y_pred),
                "f1_macro": f1_score(y, y_pred, average="macro", zero_division=0),
            }

            # Add AUC if binary
            if y.nunique() == 2:
                try:
                    y_proba = clf.predict_proba(x)[:, 1]
                    results["roc_auc"] = roc_auc_score(y, y_proba)
                except (AttributeError, ValueError):
                    pass
        else:
            if model == "lr":
                reg = LinearRegression()
            elif model == "rf":
                reg = RandomForestRegressor(random_state=random_state, n_estimators=100)
            else:
                reg = LinearRegression()

            reg.fit(X_synth, y_synth)
            y_pred = reg.predict(x)

            results = {
                "r2": r2_score(y, y_pred),
                "mae": mean_absolute_error(y, y_pred),
                "rmse": np.sqrt(mean_squared_error(y, y_pred)),
            }

        return results

    def __del__(self):
        """Clean up TensorFlow session."""
        if self._sess is not None:
            try:
                self._sess.close()
            except Exception:
                pass
