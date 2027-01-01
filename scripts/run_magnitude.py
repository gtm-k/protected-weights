"""One immutable matched magnitude control and synthetic integration probe."""

from quantlab.dense_imports import dense_transformers_imports

# Dense legacy scorers do not use Transformers optional quantized-cache integration.
dense_transformers_imports()

from quantlab.magnitude_run import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
