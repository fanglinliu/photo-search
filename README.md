# Photo Search

Find photos by describing what you want to see. SigLIP 2 ranks 100 openly licensed or public-domain photos against English or Chinese descriptions. Search runs on your computer without an API key.

## Run locally

From the project directory, install the Python dependencies and start the local server. The app was tested with Python 3.13.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python semantic_server.py
```

Open [Photo Search](http://127.0.0.1:8765/). Try `乌龟`, `冰淇淋`, or `snowy peaks reflected in a lake`. Search returns up to 20 photos that pass a similarity cutoff, with the closest matches first. You can narrow the results by category and open any photo to view its creator, source, license, and download link.

The first launch downloads the [SigLIP 2 checkpoint](https://huggingface.co/google/siglip2-base-patch16-224) (about 1.5 GB) and indexes the photos. The embedding cache in `.photo-search/` is reused on later launches and refreshed when image contents or the model change. Use `--port` to select a different localhost port.

If a managed network requires a custom certificate authority, set `REQUESTS_CA_BUNDLE` to the trusted certificate bundle before downloading the model.

## Collection

The photo files are in `public/images/`. Each entry in `public/photos.json` records its source and reuse terms. The app serves resized copies and crops gallery previews to fit the grid. The source links lead to the original file pages.

## Tests

```sh
.venv/bin/python -m unittest discover -s tests -v
```

With the model cached, run the Chinese retrieval regression against the actual gallery.

```sh
PHOTO_SEARCH_TEST_MODEL=1 .venv/bin/python -m unittest discover -s tests -v
```
