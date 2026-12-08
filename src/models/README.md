# ML Models for Growth Rate Prediction

All models in this directory are used by main.py when selecting models.

To see the list of all available models, go to `model_list.py` and look at `ModelName`
To use one of the models, go back to `src/` and run `main.py` or `run_many.py`

## Contributing
To create a new model that is usable in the standardized training/testing, you must do the following.

1. Create a new python file with a descriptive but concise name of the model, e.g. `bi_encoder.py`
2. In that file, create a class with the necessary components described by [Class Requirements](#class-requirements)
3. In `src/models/model_list.py`:
    - Import the newly created model class
    - Make sure that a snake_case version of the model name is in the `ModelName` type.
    - in `model_class_from_name()`, add a key-value pair to the dictionary, with the same key as specified in the `ModelName` Literal, and the model class as the value. 

### Class Requirements
The new model class should have the following
1. A descriptive but concise name, e.g. BiEncoder.
2. `self.trait_values` member variable (ideal, not required)
    - This should be a dataframe of †rait values for the inputs most recently calculated by a forward pass. 
    - It should have the columns: \[f"gene_trait_{i}" for i in range(num_traits)\] + \[f"env_trait_{i}" for i in range(num_traits)\]
    - It should have as many rows as there are samples being run through the forward pass.
    - The forward pass should be called in `self.fit()` and `self.predict()` when calculating values.
3. `self.seed` member variable -- Use this before generating random starting matrices during fitting
4. These function signatures:
    - `def __init__(self, num_traits:int, seed=0, loss_metric:str="mse", ...):` (replace '...' with any other parameters, e.g. `learning_rate`, `gene_regularization`, etc.)
    - `def forward(self, X_gene, X_env):`
        - parameter names and types can differ since this is a private method.
        - You can include an optional parameter for efficiency:`save_traits:bool=True`.
    - `def fit(self, X_gene:np.ndarray, X_env:np.ndarray, y:np.ndarray):`
    - `def predict(self, X_gene:np.ndarray, X_env:np.ndarray) -> np.ndarray:`
        - `predict` just calls `forward()`, except it does any changes to the inputs first (e.g. adding a bias column.)
    - `def _loss(self, predictions, targets):`
        - In the function, use the self.loss_metric ("mse" or "mape") to choose how to calculate the loss

5. No standardization/scaling of inputs inside the class. This is already handled by preprocessing.

### Using self.forward(...)
The `forward` method must be able to save the †rait values to the class's `self.traits`. member variable.
The naive approach would be to always save the traits in the forward function. This is fine to do.

If you want a more efficient method, add a `save_traits:bool = True` parameter to the `forward` function.
Next...

In `fit`:
    - during fitting (in the epochs loop), call `self.forward(..., save_traits=False)` at the appropriate time
    - after all fitting is done, call `self.forward(..., save_traits=True)` to save the traits and update the final weights
In `predict`:
    - call `self.forward(..., save_traits=True)`

For an example of how to use the `forward` function, look at `bilinear_gd.py`