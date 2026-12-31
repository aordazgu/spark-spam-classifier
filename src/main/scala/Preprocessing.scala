object Preprocessing {
  val stopwords: Set[String] = Set(
    "img", "src", "http", "https", "www", "com", "href", "nbsp",
    "quot", "gt", "lt", "amp", "html", "div", "span", "class",
    "style", "width", "height", "border", "font", "color", "size",
    "table", "bgcolor", "cellpadding", "cellspacing", "align",
    "valign", "mailto", "url", "org", "net", "edu"
  )
  def cleanText(text: String): Array[String] = {
    text.toLowerCase(java.util.Locale.ROOT)
      .replaceAll("[^a-z\\s]", " ")
      .split("\\s+")
      .filter(w => w.nonEmpty && !stopwords.contains(w))
  }
  case class Document(id: Int, split: String, fold: Int, label: String, words: Map[String, Double])

  def parse(line: String): Document = {
    val Array(id, split, f, label, text) = line.split("\t", -1)
    val fold = f.toInt
    require(Set("train", "validation", "test")(split) && Set("Spam", "Ham")(label))
    require(if (split == "train") fold >= 0 && fold < 5 else fold == -1)
    val counts = BagOfWords.compute(cleanText(text))
    require(counts.nonEmpty, "Empty message in curated sample")
    Document(id.toInt, split, fold, label, counts)
  }

  def validate(docs: Array[Document]): Unit = {
    require(docs.indices.forall(i => docs(i).id == i), "Missing or duplicate ID")
    require(docs.map(_.words).distinct.length == docs.length, "Duplicate processed message")
    require(docs.length == 8000 && docs.count(_.split == "train") == 4800 &&
      docs.count(_.split == "validation") == 1600 && docs.count(_.split == "test") == 1600)
    require((0 until 5).forall(f => docs.count(_.fold == f) == 960))
  }
}
