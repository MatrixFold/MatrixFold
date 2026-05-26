#include <torch/extension.h>
#include <stdio.h>
#include <type_traits>
#include <math.h>

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/operators.h>
#include <pybind11/stl.h>  
#include <pybind11/functional.h>
#include <pybind11/embed.h>  

namespace py = pybind11;
#define CHECK_FP(...) 1

#define BGEMM
#include <kblas.h>

template<class T>
class Vec {
public:
    py::array_t<T> x, y, z;
    Vec(py::array_t<T> x, py::array_t<T> y, py::array_t<T> z) : x(x), y(y), z(z) {}

    Vec(py::object py_vecs) {
        x = py_vecs.attr("x").cast<py::array_t<T>>();
        y = py_vecs.attr("y").cast<py::array_t<T>>();
        z = py_vecs.attr("z").cast<py::array_t<T>>();
    }
    Vec operator-(const Vec& other) const {
        return Vec(x - other.x, y - other.y, z - other.z);
    }
    Vec operator+(const Vec* other) const {
        return Vec(x + other.x, y + other.y, z + other.z);
    }

    py::object ret_namedtuple() {
        py::object Vecs = py::module_::import("collections").attr("namedtuple")("Vecs", "x y z");
        return Vecs(x, y, z);
    }

    std::string get_string() {
        std::ostringstream out;

        auto out_func = [&out](py::buffer_info& buf, T* ptr, std::string x) {
            out << "shape:[";
            for (int i : buf.shape) {
                out << i << ",";
            }
            out << "] ";
            out << x << ": [";
            for (int i = 0; i < buf.shape[0]; ++i) {
                out << "[";
                for (int j = 0; j < buf.shape[1]; ++j) {
                    if (j > 0) out << ", "; // 在元素之间添加逗号和空格作为分隔符
                    out << ptr[i * buf.strides[0] / sizeof(T) + j * buf.strides[1] / sizeof(T)];
                }
                if (i < buf.shape[0] - 1) out << "], ";
                else out << "]";
            }
            out << "]\n";
            };
        auto buf_x = x.request(); // 获取数组的缓冲区信息
        auto ptr_x = static_cast<T*>(buf_x.ptr); // 获取指向数组数据的指针
        out_func(buf_x, ptr_x, "x");

        auto buf_y = y.request();
        auto ptr_y = static_cast<T*>(buf_y.ptr);
        out_func(buf_y, ptr_y, "y");

        auto buf_z = z.request();
        auto ptr_z = static_cast<T*>(buf_z.ptr);
        out_func(buf_z, ptr_z, "z");

        return out.str();
    }
};

template<class T>
class Rot {
public:
    py::array_t<T> xx, xy, xz, yx, yy, yz, zx, zy, zz;
    Rot(
        py::array_t<T> xx, py::array_t<T> xy, py::array_t<T> xz,
        py::array_t<T> yx, py::array_t<T> yy, py::array_t<T> yz,
        py::array_t<T> zx, py::array_t<T> zy, py::array_t<T> zz
    ) : xx(xx), xy(xy), xz(xz), yx(yx), yy(yy), yz(yz), zx(zx), zy(zy), zz(zz) {}
    
    Rot(py::object py_vecs) {
        xx = py_vecs.attr("xx").cast<py::array_t<T>>();
        xy = py_vecs.attr("xy").cast<py::array_t<T>>();
        xz = py_vecs.attr("xz").cast<py::array_t<T>>();
        yx = py_vecs.attr("yx").cast<py::array_t<T>>();
        yy = py_vecs.attr("yy").cast<py::array_t<T>>();
        yz = py_vecs.attr("yz").cast<py::array_t<T>>();
        zx = py_vecs.attr("zx").cast<py::array_t<T>>();
        zy = py_vecs.attr("zy").cast<py::array_t<T>>();
        zz = py_vecs.attr("zz").cast<py::array_t<T>>();
    }

    py::object ret_namedtuple() {
        py::object Rots = py::module_::import("alphafold.model.r3").attr("Rots");
        // py::object Rots = py::module_::import("collections").attr("namedtuple")("Rots", "xx xy xz yx yy yz zx zy zz");
        return Rots(xx, xy, xz, yx, yy, yz, zx, zy, zz);
    }
};




template<class T>
class r3_cal {
public:
    static py::array_t<T> squared_difference(py::array_t<T> a, py::array_t<T> b) {
        auto buf_a = a.request();
        auto buf_b = b.request();
        auto result = py::array_t<T>(a.size());
        auto buf_result = result.request();

        assert(buf_a.shape == buf_b.shape);

        for (int i = 0; i < buf_a.size; ++i) {
            auto ptr_a = static_cast<T*>(buf_a.ptr);
            auto ptr_b = static_cast<T*>(buf_b.ptr);
            auto ptr_result = static_cast<T*>(buf_result.ptr);
            ptr_result[i] = (ptr_a[i] - ptr_b[i]) * (ptr_a[i] - ptr_b[i]);
        }

        return result.reshape(buf_a.shape);
    }
    static py::array_t<T> vecs_squared_distance(const Vec<T>& a, const Vec<T>& b) {
        auto diff_x = squared_difference(a.x, b.x);
        auto diff_y = squared_difference(a.y, b.y);
        auto diff_z = squared_difference(a.z, b.z);
        // 将三个分量的平方差相加
        auto result = diff_x + diff_y + diff_z;
        return result;
    }
    static Vec<T> rots_mul_vecs(Rot<T> m, Vec<T> v) {
        return Vec<T>(
            m.xx * v.x + m.xy * v.y + m.xz * v.z,
            m.yx * v.x + m.yy * v.y + m.yz * v.z,
            m.zx * v.x + m.zy * v.y + m.zz * v.z
        );
    }
    static Rot<T> rots_mul_rots(Rot<T> a, Rot<T> b) {
        return Rot<T>(
            a.xx * b.xx + a.xy * b.yx + a.xz * b.zx,
            a.xx * b.xy + a.xy * b.yy + a.xz * b.zy,
            a.xx * b.xz + a.xy * b.yz + a.xz * b.zz,
            a.yx * b.xx + a.yy * b.yx + a.yz * b.zx,
            a.yx * b.xy + a.yy * b.yy + a.yz * b.zy,
            a.yx * b.xz + a.yy * b.yz + a.yz * b.zz,
            a.zx * b.xx + a.zy * b.yx + a.zz * b.zx,
            a.zx * b.xy + a.zy * b.yy + a.zz * b.zy,
            a.zx * b.xz + a.zy * b.yz + a.zz * b.zz
        );
    }
};

PYBIND11_MODULE(r3_op, m) {
    py::class_<Vec<float>>(m, "Vec")
        .def(py::init<py::array_t<float>, py::array_t<float>, py::array_t<float> >())
        .def(py::init<py::object>())
        .def("ret_namedtuple", &Vec<float>::ret_namedtuple, "ret_namedtuple")
        .def("__repr__", &Vec<float>::get_string)
        .def(py::self - py::self);

    py::class_<Rot<float>>(m, "Rot")
        .def(py::init<
            py::array_t<float>, py::array_t<float>, py::array_t<float>,
            py::array_t<float>, py::array_t<float>, py::array_t<float>,
            py::array_t<float>, py::array_t<float>, py::array_t<float>
        >())
        .def(py::init<py::object>())
        .def("ret_namedtuple", &Rot<float>::ret_namedtuple, "ret_namedtuple");
    
    py::class_<r3_cal<float>>(m, "r3_cal")
        .def(py::init<>())
        .def_static("rots_mul_vecs", &r3_cal<float>::rots_mul_vecs, "docs")
        .def_static("rots_mul_rots", &r3_cal<float>::rots_mul_rots, "rots_mul_rots")
        .def_static("squared_difference", &r3_cal<float>::squared_difference, "squared_difference")
        .def_static("vecs_squared_distance", &r3_cal<float>::vecs_squared_distance, "vecs_squared_distance");

}