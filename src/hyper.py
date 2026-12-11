import numpy as np
import pandas as pd

class GridSearch:
    def __init__(self, grid, extend_edges=True, edge_limits=None):
        self.grid = grid
        self.extend_edges = extend_edges
        if self.extend_edges:
            vals_by_arg = {}
            for g in self.grid:
                for k, v in g.items():
                    if k in vals_by_arg:
                        vals_by_arg[k].append(v)
                    else:
                        vals_by_arg[k] = [v]
            self.bounds = {k: [np.min(v), np.max(v)] for k, v in vals_by_arg.items() if k in self.extend_edges}
        else:
            self.bounds = {}
        self.edge_limits = edge_limits

    def find(self, fn):
        first_res = fn(self.grid[0])
        is_multitarget = hasattr(first_res, '__len__') and not isinstance(first_res, (str, dict))

        if not is_multitarget:
            # Single-target scalar evaluation (original behavior)
            results = [first_res] + [fn(xi) for xi in self.grid[1:]]
            results = np.array(results)
            idx_best = np.argmax(results)
            if self.extend_edges is not None:
                while True:
                    new_hyp = {}
                    extend = False
                    for k, v in self.grid[idx_best].items():
                        if (k in self.extend_edges) and (v in self.bounds[k]):
                            if not ((v / 2 < self.edge_limits[k][0]) or (v * 2 > self.edge_limits[k][1])):
                                extend = True
                                if v == self.bounds[k][0]:
                                    new_hyp[k] = v / 2
                                    self.bounds[k][0] = v / 2
                                else:
                                    new_hyp[k] = v * 2
                                    self.bounds[k][1] = v * 2
                            else:
                                print(f'Exceeded limit for hyperparameter {k}')
                        else:
                            new_hyp[k] = v
                    if extend:
                        self.grid.append(new_hyp)
                        results = np.append(results, fn(new_hyp))
                        idx_best = np.argmax(results)
                    else:
                        break
            results_df = pd.DataFrame(self.grid)
            results_df['score'] = results
            best_model = self.grid[idx_best]
            return best_model, results_df
        else:
            # Multi-target vector evaluation (e.g. P=1000 parcels)
            P = len(first_res)
            grid_results = [first_res] + [fn(xi) for xi in self.grid[1:]]
            results_mat = np.array(grid_results) # (len(grid), P)

            target_scores = [list(results_mat[:, p]) for p in range(P)]
            target_grid = [list(self.grid) for p in range(P)]
            target_bounds = [{k: list(self.bounds[k]) for k in self.bounds} for _ in range(P)]
            idx_best = np.argmax(results_mat, axis=0) # (P,)

            if self.extend_edges is not None:
                max_iter = 25
                for _ in range(max_iter):
                    extend_high_groups = {}
                    extend_low_groups = {}
                    for p in range(P):
                        best_g = target_grid[p][idx_best[p]]
                        for k, v in best_g.items():
                            if k in self.extend_edges:
                                b = target_bounds[p][k]
                                if v == b[1] and (v * 2 <= self.edge_limits[k][1]):
                                    new_v = v * 2
                                    target_bounds[p][k][1] = new_v
                                    extend_high_groups.setdefault((k, new_v), []).append(p)
                                elif v == b[0] and (v / 2 >= self.edge_limits[k][0]):
                                    new_v = v / 2
                                    target_bounds[p][k][0] = new_v
                                    extend_low_groups.setdefault((k, new_v), []).append(p)

                    if not extend_high_groups and not extend_low_groups:
                        break

                    for (k, new_v), p_sub in extend_high_groups.items():
                        new_hyp = dict(self.grid[0])
                        new_hyp[k] = new_v
                        new_scores = fn(new_hyp, target_subset=p_sub)
                        for i, p in enumerate(p_sub):
                            target_grid[p].append(new_hyp)
                            target_scores[p].append(new_scores[i] if hasattr(new_scores, '__len__') else new_scores)
                            idx_best[p] = int(np.argmax(target_scores[p]))

                    for (k, new_v), p_sub in extend_low_groups.items():
                        new_hyp = dict(self.grid[0])
                        new_hyp[k] = new_v
                        new_scores = fn(new_hyp, target_subset=p_sub)
                        for i, p in enumerate(p_sub):
                            target_grid[p].append(new_hyp)
                            target_scores[p].append(new_scores[i] if hasattr(new_scores, '__len__') else new_scores)
                            idx_best[p] = int(np.argmax(target_scores[p]))

            best_models = [target_grid[p][idx_best[p]] for p in range(P)]
            best_scores = np.array([target_scores[p][idx_best[p]] for p in range(P)])
            return best_models, {'scores': best_scores, 'idx_best': idx_best}

def search_hyperparameters_cv(x, y, folds, metric_fn, hyper_fn, model_cls):
    def train_one(hyp, target_subset=None):
        if target_subset is not None and y.ndim > 1:
            y_curr = y[:, target_subset]
        else:
            y_curr = y
        all_preds = np.zeros_like(y_curr)
        for fold in np.unique(folds):
            test_mask = (folds == fold)
            train_mask = (folds != fold)
            y_train, y_test = y_curr[train_mask], y_curr[test_mask]
            if isinstance(x, dict):
                x_train = {k: v[train_mask] for k, v in x.items()}
                x_test = {k: v[test_mask] for k, v in x.items()}
            else:
                x_train, x_test = x[train_mask], x[test_mask]
            model = model_cls(**hyp)
            model.fit(x_train, y_train)
            all_preds[test_mask] = model.predict(x_test)
        return metric_fn(y_curr, all_preds)
    
    hyperopt = hyper_fn()
    best_model, results = hyperopt.find(train_one)
    if isinstance(best_model, list):
        return [model_cls(**bm) for bm in best_model], results
    else:
        best_model = model_cls(**best_model)
        return best_model, results
