.PHONY: all notes labs clean distclean

all: igmis.pdf igmis-labs.pdf

notes: igmis.pdf

labs: igmis-labs.pdf

igmis.pdf: igmis.tex preamble.tex $(wildcard */chap*.tex)
	latexmk -pdf -g -interaction=nonstopmode -halt-on-error igmis.tex

igmis-labs.pdf: igmis-labs.tex preamble.tex $(wildcard */lab*.tex)
	latexmk -pdf -g -interaction=nonstopmode -halt-on-error igmis-labs.tex

clean:
	latexmk -c igmis.tex
	latexmk -c igmis-labs.tex
	rm -f igmis.run.xml igmis.synctex.gz igmis-labs.run.xml igmis-labs.synctex.gz

distclean: clean
	rm -f igmis.pdf igmis-labs.pdf
