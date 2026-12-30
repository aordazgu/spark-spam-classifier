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
  case class Document(id: Int, split: String, label: String, words: Map[String, Double])

  def parse(line: String, id: Int): Document = {
    val Array(split, label, text) = line.split("\\t", -1)
    require(Set("train", "test")(split) && Set("Spam", "Ham")(label))
    Document(id, split, label, BagOfWords.compute(cleanText(text)))
  }
}
