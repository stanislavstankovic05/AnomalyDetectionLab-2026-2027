from data import Data
from models import GaussianMixtureModel

BLOB_COUNTS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30, 40, 50, 70]


def main():
    data = Data()
    previous_bic = None
    for n_blobs in BLOB_COUNTS:
        model = GaussianMixtureModel(data, k=None, n_components=n_blobs, whiten=True, n_init=2)
        model.predict()
        print(f"{n_blobs} blobs: BIC {model.bic:.0f}", flush=True)
        if previous_bic is not None:
            print(f"  drop from the previous row: {previous_bic - model.bic:.0f}", flush=True)
        previous_bic = model.bic


if __name__ == "__main__":
    main()
