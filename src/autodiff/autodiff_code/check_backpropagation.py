from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize

#Settings
SOURCE = 'main.py'
DT = 1e-3
STEPS = 10

#Load the solver through initial-state setup, without running its main loop.
sys.path.insert(0, str(Path(SOURCE).resolve().parent))
source = Path(SOURCE).read_text()
marker = 'state = prepareState(state)'
stop = source.index(marker) + len(marker)
solver = {'__name__': 'backprop_test', '__file__': SOURCE}
exec(compile(source[:stop], SOURCE, 'exec'), solver)

jax, jnp = solver['jax'], solver['jnp']
initial = solver['state']
parameters = solver['DEFAULT_PARAMETERS']
volumes = solver['operators']['cell_volumes']
weights = volumes/jnp.sum(volumes)

#Observe the final conformation-trace field.
@jax.jit
def prediction(Wi):
    Wi = jnp.asarray(Wi, dtype=parameters.dtype)
    inputs = parameters.at[0].set(Wi)
    state, _ = solver['fixed_run'](initial, DT, STEPS, parameters=inputs)
    return jnp.trace(state[15], axis1=1, axis2=2)

#Generate synthetic data using the configured Wi.
Wi_true = float(parameters[0])
target = jax.lax.stop_gradient(prediction(parameters[0]))
scale = jnp.maximum(jnp.sqrt(jnp.sum(weights*(target - 3.0)**2)), 1e-6)

#Optimize log(Wi) so Wi remains positive.
def loss(log_Wi):
    error = (prediction(jnp.exp(log_Wi)) - target)/scale
    return 0.5*jnp.sum(weights*error**2)

value_and_gradient = jax.jit(jax.value_and_grad(loss))
start = np.log(0.8*Wi_true)

#Compare AD against centered finite differences.
value, ad = value_and_gradient(jnp.asarray(start))
print('True Wi:', Wi_true, flush=True)
print('Starting Wi:', np.exp(start), flush=True)
print('AD:', float(ad), flush=True)

for epsilon in (1e-2, 1e-3, 1e-4):
    fd = (loss(start + epsilon) - loss(start - epsilon))/(2*epsilon)
    error = abs(float(ad) - float(fd))/max(abs(float(ad)), abs(float(fd)), 1e-14)
    print('epsilon:', epsilon, 'FD:', float(fd), 'relative error:', error, flush=True)

#Recover Wi using the AD gradient.
def objective(x):
    value, gradient = value_and_gradient(jnp.asarray(x[0]))
    return float(value), np.array([float(gradient)])

result = minimize(objective, np.array([start]), jac=True, method='BFGS',
                  options={'gtol': 1e-8, 'maxiter': 30})
Wi_recovered = float(np.exp(result.x[0]))
error = abs(Wi_recovered - Wi_true)/Wi_true
print('Recovered Wi:', Wi_recovered)
print('Relative error:', error)
print('Converged:', result.success)
print('Message:', result.message)
