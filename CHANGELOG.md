# Changelog

## [0.4.1](https://github.com/juanjosecas/PharmaToxAI/compare/pharmatoxai-v0.4.0...pharmatoxai-v0.4.1) (2027-01-01)


### Documentation

* correct uv environment verification and direct Jupyter launch ([8f97f9d](https://github.com/juanjosecas/PharmaToxAI/commit/8f97f9de7acf0c5043a9811f220c978a252079fb))
* explain uv, Conda and pip environments for Jupyter and Python scripts ([e3fd032](https://github.com/juanjosecas/PharmaToxAI/commit/e3fd032895d3f5770a7843e751f1c06be0845b3f))

## [0.4.0](https://github.com/juanjosecas/PharmaToxAI/compare/pharmatoxai-v0.3.0...pharmatoxai-v0.4.0) (2026-12-05)


### Features

* add independent outer QSAR CV and label training-only metrics ([73f6212](https://github.com/juanjosecas/PharmaToxAI/commit/73f621281bc6b553ee907d6f384718195a483c0f))
* automate validated releases ([#111](https://github.com/juanjosecas/PharmaToxAI/issues/111)) ([7195dca](https://github.com/juanjosecas/PharmaToxAI/commit/7195dcab59b442e3d6fb91a4656f877b14fa9f03))
* support uv installation on Linux, Windows and macOS ([#109](https://github.com/juanjosecas/PharmaToxAI/issues/109)) ([dc76fae](https://github.com/juanjosecas/PharmaToxAI/commit/dc76faedef47250ff0fddecc1ea2e9f7b869c7b5))


### Bug Fixes

* **ad:** exclude self-distance when calibrating kNN threshold ([f69e7d6](https://github.com/juanjosecas/PharmaToxAI/commit/f69e7d6666635bac7f5762f6f59eeeeba6adfe42))
* **ad:** match effective neighbor count at calibration and inference ([15fd411](https://github.com/juanjosecas/PharmaToxAI/commit/15fd411032bcce0e25fcaf4c66d44d096b8a86a4))
* allow unshuffled classification folds with sklearn validation ([b3df2ff](https://github.com/juanjosecas/PharmaToxAI/commit/b3df2ff77427a37886ddefc8dafd8ad8b0238fd8))
* avoid pandas groupby apply deprecation in scaffold split ([d61900e](https://github.com/juanjosecas/PharmaToxAI/commit/d61900e6a9d824f3897b2304f6a891ea7c14a838))
* avoid validation-informed scaler selection in QSAR CV ([be757fd](https://github.com/juanjosecas/PharmaToxAI/commit/be757fdfe3900e8536b2310b9a6e80c96446fe41))
* **eda:** return PCA covariance eigenvalues instead of singular values ([7c80b20](https://github.com/juanjosecas/PharmaToxAI/commit/7c80b203892dac9ffe42784a46d72467f9bb94b5))
* fit classification imputers and RFE within each CV fold ([c390891](https://github.com/juanjosecas/PharmaToxAI/commit/c390891977997b0eb3789e783c03764329619c6c))
* fit cross-validation imputers inside each training fold ([b4daa4b](https://github.com/juanjosecas/PharmaToxAI/commit/b4daa4bfafb1b496d37fcbb9b848fc028ed3c06d))
* fit QSAR PCA on training data only to prevent holdout leakage ([546de08](https://github.com/juanjosecas/PharmaToxAI/commit/546de08cea666e9af61a6f2b231af70200d3d9e3))
* keep scaler choice independent of validation folds and order SMOTE after preprocessing ([5089f99](https://github.com/juanjosecas/PharmaToxAI/commit/5089f997f8239d1c8e18df428fb50c71786e1c5a))
* move regression imputation and RFE into fold-fitted pipeline ([832a7bb](https://github.com/juanjosecas/PharmaToxAI/commit/832a7bb848e4cab101711d2d0885e596f87dbde6))
* **nn:** fit preprocessing on internal training split only ([af12451](https://github.com/juanjosecas/PharmaToxAI/commit/af124513a75c2819bc7ef2b7bc51e3d7b5ed7ffd))
* remove mandatory PyTDC dependency and deprecate TDC loader ([#110](https://github.com/juanjosecas/PharmaToxAI/issues/110)) ([076b2f2](https://github.com/juanjosecas/PharmaToxAI/commit/076b2f2b066ee5b01359a6a6d9c540269d154025))
* use valid refit parameter for single-metric QSAR tuning ([34155e7](https://github.com/juanjosecas/PharmaToxAI/commit/34155e7e200f17fbd1eff82cb2df6dac2e464d7f))


### Performance Improvements

* **ad:** use leave-one-out neighbor search without dense distance matrix ([8dc616e](https://github.com/juanjosecas/PharmaToxAI/commit/8dc616e9d84669ef4774bf6badfc749f2302748a))


### Documentation

* cite upstream molecular Transformer and CNN implementations ([3bf9fcf](https://github.com/juanjosecas/PharmaToxAI/commit/3bf9fcf8c61580b88fbaaaeabbce786e5439625d))
* cite upstream molecular Transformer and CNN implementations ([de16eea](https://github.com/juanjosecas/PharmaToxAI/commit/de16eea66dcaec2e8c19d24cfb4a9db5c5ded95c))
* remove obsolete agent context and redundant edit-era guides ([d043c0e](https://github.com/juanjosecas/PharmaToxAI/commit/d043c0eb1010345bb72a32872973562cc7fa28b3))
