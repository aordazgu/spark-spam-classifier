import Preprocessing.Document

object Evaluation {
  case class Counts(tp: Int, fp: Int, tn: Int, fn: Int) {
    private def ratio(a: Int, b: Int) = if (b == 0) 0.0 else a.toDouble / b
    def accuracy = ratio(tp + tn, tp + fp + tn + fn)
    def precision = ratio(tp, tp + fp)
    def recall = ratio(tp, tp + fn)
    def f1 = ratio(2 * tp, 2 * tp + fp + fn)
  }
  def score(actual: Array[String], predictions: Array[String]): Counts = {
    require(actual.nonEmpty && predictions.length == actual.length)
    require((actual ++ predictions).forall(Set("Ham", "Spam")))
    def count(a: String, b: String) =
      actual.indices.count(i => actual(i) == a && predictions(i) == b)
    Counts(count("Spam","Spam"), count("Ham","Spam"), count("Ham","Ham"), count("Spam","Ham"))
  }
  def choose(validation: Array[Document], results: Array[(Int, Counts)]): Int = {
    require(validation.nonEmpty && validation.forall(_.split == "validation"))
    results.maxBy { case (k, counts) => (counts.f1, -k) }._1
  }
}
