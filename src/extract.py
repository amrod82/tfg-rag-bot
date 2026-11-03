from ingest.config import cargar_config, ruta_raiz

import pymupdf

for file in ruta_raiz().glob("data/pdf/*.pdf"):
    pdf = file.stem
    config = cargar_config(pdf)
    print(f"Configuración para {pdf}:")
    print(config)

    inicio, fin = config["paginas_incluidas"]
    print(f"Extrayendo páginas {inicio} a {fin} del PDF {pdf}...")

    doc = pymupdf.open(file) # open a document
    out = open(f"output_{pdf}.txt", "wb") # create a text output
    for page in doc: # iterate the document pages
        text = page.get_text().encode("utf8") # get plain text (is in UTF-8)
        out.write(text) # write text of page
        out.write(bytes((12,))) # write page delimiter (form feed 0x0C)
    out.close()
    doc.close()