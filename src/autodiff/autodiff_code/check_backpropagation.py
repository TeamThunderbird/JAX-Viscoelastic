import ast
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

#Settings
SOURCE = Path(__file__).resolve().parents[2]/'main'/'main.py'
DT = 1e-3
STEPS = 10

#Load the solver through initial-state setup, without running its main loop.
#Enable backprop before the builders capture the setting.
tree = ast.parse(SOURCE.read_text(), filename=str(SOURCE))
for index, node in enumerate(tree.body):
    if ast.unparse(node) == 'state = prepareState(state)':
        tree.body = tree.body[:index + 1]
        break
else:
    raise RuntimeError(f'Initial-state setup not found in {SOURCE}')
for node in tree.body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'ENABLE_BACKPROP' for t in node.targets):
        node.value = ast.Constant(True)

solver = {'__name__': 'backprop_test', '__file__': str(SOURCE)}
exec(compile(ast.fix_missing_locations(tree), str(SOURCE), 'exec'), solver)

jax, jnp = solver['jax'], solver['jnp']
initial = solver['state']
parameters = solver['operators']['parameters']
volumes = solver['operators']['cell_volumes']
weights = volumes/jnp.sum(volumes)

#Observe the final conformation-trace field.
@jax.jit
def prediction(Wi):
    Wi = jnp.asarray(Wi, dtype=parameters.dtype)
    inputs = parameters.at[0].set(Wi)
    state, diagnostics = solver['fixed_run'](initial, DT, STEPS, parameters=inputs)
    ok = jnp.all(jnp.stack(tuple(diagnostics[i] for i in (4, 9, 10, 11))))
    return jnp.where(ok, jnp.trace(state[15], axis1=1, axis2=2), jnp.nan)

#Generate synthetic data using the configured Wi.
Wi_true = float(parameters[0])
target = jax.lax.stop_gradient(prediction(parameters[0]))
if not np.all(np.isfinite(np.asarray(target))):
    raise RuntimeError('Reference trajectory failed a stage convergence check.')
scale = jnp.maximum(jnp.sqrt(jnp.sum(weights*(target - 3.0)**2)), 1e-6)

#Optimize log(Wi) so Wi remains positive.
def loss(log_Wi):
    error = (prediction(jnp.exp(log_Wi)) - target)/scale
    return 0.5*jnp.sum(weights*error**2)

value_and_gradient = jax.jit(jax.value_and_grad(loss))
start = np.log(0.8*Wi_true)

#Compare AD against centered finite differences.
value, ad = value_and_gradient(jnp.asarray(start))
if not np.all(np.isfinite([float(value), float(ad)])):
    raise RuntimeError('The starting trajectory or adjoint did not converge.')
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
